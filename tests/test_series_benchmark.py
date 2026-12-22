# SPDX-License-Identifier: SUL-1.0
"""Tests historical benchmark parsing and calendar joins without downloads."""

import dataclasses
import datetime
import hashlib
import pathlib
import runpy
import zipfile

import numpy as np
import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SERIES = runpy.run_path(str(_ROOT / "benchmarks" / "series.py"))
_FIRST = datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC)
_HOUR = datetime.timedelta(hours=1)


def test_energy_checksum(tmp_path: pathlib.Path) -> None:
    """Parses only the expected raw CSV bytes, even if the ZIP looks valid."""
    source = _SERIES["_SOURCES"]["energy"]
    archive = tmp_path / "energy.zip"
    csv = b'date,Appliances,lights\n"2020-01-01 00:00:00","  60",9\n'
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr(source.member, csv)
    with pytest.raises(ValueError, match="SHA-256"):
        _SERIES["_read"](archive, source)
    sample = dataclasses.replace(
        source, sha256=hashlib.sha256(csv).hexdigest(), size=len(csv)
    )
    assert _SERIES["_read"](archive, sample) == {_FIRST: 60.0}


def test_hourly_gaps(tmp_path: pathlib.Path) -> None:
    """Checks gaps at a test cutoff, a missing lag and the weekly warm-up."""
    source = _SERIES["_SOURCES"]["beijing"]
    # The first test window starts at hour 216, a missing measurement.
    lines = ["year,month,day,hour,pm2.5"]
    for index in range(13 * 24):
        time = _FIRST + index * _HOUR
        value = "NA" if index == 216 else str(index)
        lines.append(f"{time:%Y,%m,%d,%H},{value}")
    raw = "\n".join(lines).encode("utf-8")
    sample = dataclasses.replace(
        source,
        sha256=hashlib.sha256(raw).hexdigest(),
        size=len(raw),
        train_days=2,
        test_days=2,
    )
    archive = tmp_path / "hourly.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr(sample.member, raw)
    readings = _SERIES["_read"](archive, sample)
    data = _SERIES["_lagged"](readings, sample)
    assert data.decision_times[0] == _FIRST + 7 * 24 * _HOUR
    for hour in (216, 218, 240):
        assert _FIRST + hour * _HOUR not in data.decision_times
    index = data.decision_times.index(_FIRST + 217 * _HOUR)
    np.testing.assert_array_equal(data.x[index], [215, 193, 49])
    assert data.available_at[index] == _FIRST + 216 * _HOUR
    assert data.label_ends[index] == _FIRST + 218 * _HOUR
    _SERIES["_check"](data, sample)
