# SPDX-License-Identifier: SUL-1.0
"""Exercise calendar alignment, aggregation and caching of trip records."""

import dataclasses
import hashlib
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import datasets

_HOURLY = "uber_tlc_hourly"
_DAILY = "uber_tlc_daily"


def _archive(monkeypatch, rows):
    """Serves two views from one archive with known observations."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            datasets.CATALOG[_DAILY].member,
            "Pickup_date,locationID\n" + rows,
        )
    payload = buffer.getvalue()
    for name, periods in ((_DAILY, 3), (_HOURLY, 72)):
        item = dataclasses.replace(
            datasets.CATALOG[name],
            periods=periods,
            size=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
        )
        monkeypatch.setitem(datasets.CATALOG, name, item)
    monkeypatch.setattr(datasets, "_download", lambda item: payload)


def test_pickup_archive(monkeypatch, tmp_path):
    """Daily and hourly views share a cache and preserve unknown spans."""
    _archive(
        monkeypatch,
        "2015-01-02 02:59:59,2\n"
        "2015-01-01 22:35:08,1\n"
        "2015-01-02 00:01:00,2\n"
        "2015-01-01 22:35:08,1\n"
        "2015-01-03 00:00:00,1\n",
    )
    daily = datasets.load_dataset(
        _DAILY, targets=["2", "1"], cache_dir=tmp_path
    )
    assert daily.unique_id.tolist() == ["2"] * 3 + ["1"] * 3
    np.testing.assert_equal(daily.y.to_numpy(), [np.nan, 2, np.nan, 2, 0, 1])
    hourly = datasets.load_dataset(
        _HOURLY, targets=["2"], cache_dir=tmp_path, offline=True
    )
    assert len(hourly) == 72
    assert hourly.y.isna().sum() == 69
    assert hourly.y.dropna().tolist() == [1, 0, 1]
    trimmed = datasets.load_dataset(
        _HOURLY,
        targets=["2"],
        cache_dir=tmp_path,
        offline=True,
        active_only=True,
    )
    assert trimmed.equals(hourly.dropna().reset_index(drop=True))
    assert trimmed.ds.iloc[-1] == pd.Timestamp("2015-01-02 02:00")


def test_pickup_chunk_boundaries(monkeypatch):
    """Unselected chunks are skipped and a bin can span several chunks."""
    _archive(
        monkeypatch,
        "2015-01-01 00:00:00,1\n" * 250_000
        + "2015-01-03 23:59:59,2\n" * 250_003,
    )
    data = datasets.load_dataset(_DAILY, targets=["2"], active_only=True)
    assert data.y.tolist() == [250_003]
    assert data.ds.tolist() == [pd.Timestamp("2015-01-03")]


@pytest.mark.parametrize(
    "row, message",
    [
        ("2014-12-31 23:59:59,1", "outside the reporting calendar"),
        ("2015-01-04 00:00:00,1", "outside the reporting calendar"),
        ("2015-01-01 00:00:00,2", "No pickups for location 1"),
    ],
)
def test_unexpected_pickups(monkeypatch, row, message):
    _archive(monkeypatch, row + "\n")
    with pytest.raises(ValueError, match=message):
        datasets.load_dataset(_HOURLY, targets=["1"])
