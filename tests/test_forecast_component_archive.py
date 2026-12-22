# SPDX-License-Identifier: SUL-1.0
"""Portable component archives and marginal draw statistics."""

import hashlib
import json
import struct

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _component_archive
from falak_ml.forecast.components import Components


def _paths():
    """Creates two repeated wall times at the autumn DST transition."""
    dates = pd.date_range(
        "2024-11-03 05:00:00.000000007", periods=2, freq="h", tz="UTC"
    ).tz_convert("America/New_York")
    late = dates + np.timedelta64(3, "ns")
    static = pd.DataFrame(
        {
            "region": ["São Paulo", "東京"],
            "sites": pd.array([2**64 - 1, 9], dtype="UInt64"),
            "open": pd.array([True, False], dtype="boolean"),
            "zone": pd.array(["010", "001"], dtype="string"),
            "size": np.array([1.2, -1.5], dtype="float32"),
        },
        index=["east", "西"],
    )
    static.columns.name = "attributes"
    return Components(
        np.arange(12).reshape(3, 2, 2),
        axes=("sample", "time", "component"),
        components=["西", "east"],
        dates=dates,
        available_at=np.column_stack([dates, late]),
        static=static,
    )


def _assert_labels(first, second):
    """Checks releases, fixed attributes and normalized axes."""
    assert first.components == second.components
    pd.testing.assert_index_equal(first.dates, second.dates)
    pd.testing.assert_frame_equal(first.available_at, second.available_at)
    pd.testing.assert_frame_equal(first.static, second.static)


def test_archive_round_trip_preserves_instants_and_sample_order(tmp_path):
    paths = _paths()
    path = tmp_path / "simulations.fvc"
    paths.save(path)
    result = Components.load(str(path))
    _assert_labels(result, paths)
    assert result.dates[1] - result.dates[0] == np.timedelta64(1, "h")
    assert result.available_at.iloc[0, 1].nanosecond == 10
    assert result.shape == (2, 2, 3)
    np.testing.assert_array_equal(result.to_array(), paths.to_array())
    result.save(path)
    pd.testing.assert_frame_equal(
        Components.load(path).to_frame(), paths.to_frame()
    )


def test_archive_singleton_axes_and_exact_values(tmp_path):
    path = tmp_path / "data"
    values = np.array([-0.0, np.nextafter(0.0, 1.0), np.finfo(float).max])
    original = Components(values, dates=pd.date_range("2021", periods=3))
    original.save(str(path))
    result = Components.load(path)
    assert result.shape == (3, 1, 1)
    assert result.available_at is None
    assert result.static is None
    assert result.to_array().tobytes() == values.tobytes()


def test_replacement_failure_keeps_previous_archive(tmp_path, monkeypatch):
    def fail(*_):
        raise OSError("write interrupted")

    path = tmp_path / "record"
    paths = _paths()
    paths.save(path)
    monkeypatch.setattr(_component_archive.os, "replace", fail)
    with pytest.raises(OSError, match="interrupted"):
        paths.mean().save(path)
    assert list(tmp_path.iterdir()) == [path]
    assert Components.load(path).shape == paths.shape


def test_archive_size_limits(tmp_path, monkeypatch):
    path = tmp_path / "record"
    paths = _paths()
    paths.save(path)
    monkeypatch.setattr(_component_archive, "_MAX_DATA", 8)
    with pytest.raises(ValueError, match="size"):
        paths.save(path)
    with pytest.raises(ValueError, match="size"):
        Components.load(path)


def test_rejects_corruption_and_foreign_files(tmp_path):
    path = tmp_path / "record"
    _paths().save(path)
    raw = path.read_bytes()
    for damaged in (
        b"",
        b"unrecognized data" * 10,
        raw[1:],
        raw[:-1],
        raw + b"!",
        raw[:15] + b"!" + raw[16:],
        raw[:-40] + bytes(8) + raw[-32:],
    ):
        path.write_bytes(damaged)
        with pytest.raises(ValueError, match="archive"):
            Components.load(path)


def _modify(path, *, field=None, value=None, binary=None):
    """Alters an archive and recomputes the digest to test deeper checks."""
    raw = path.read_bytes()
    magic, length = struct.unpack("<8sI", raw[:12])
    metadata = json.loads(raw[12 : 12 + length])
    data = bytearray(raw[12 + length : -32])
    if field is not None:
        metadata[field] = value
    if binary is not None:
        offset, block = binary
        data[offset : offset + len(block)] = block
    header = json.dumps(metadata).encode("ascii")
    body = struct.pack("<8sI", magic, len(header)) + header + data
    path.write_bytes(body + hashlib.sha256(body).digest())


@pytest.mark.parametrize(
    "field,value",
    [
        ("version", 2),
        ("version", True),
        ("shape", [2, 2, 2**100]),
        ("shape", [2, 2, False]),
        ("components", ["duplicate", "duplicate"]),
        ("components", [1, 2]),
        ("releases", 0),
        ("static", [None, {}]),
        ("static", [np.inf, {"cost": ["int64", [1, 2]]}]),
        ("static", [None, {"cost": [">f8", [1.0, 2.0]]}]),
        ("static", [None, {"cost": ["int64", [1, True]]}]),
        ("static", [None, {"cost": ["float32", [1.0, 1.1]]}]),
        ("static", [None, {"ds": ["string", ["a", "b"]]}]),
        ("extra", None),
    ],
)
def test_valid_checksum_still_requires_valid_metadata(tmp_path, field, value):
    path = tmp_path / "record"
    _paths().save(path)
    _modify(path, field=field, value=value)
    with pytest.raises(ValueError, match="archive"):
        Components.load(path)


def test_joins_components_saved_by_another_pandas_version(tmp_path):
    """pandas 2 records text as object, pandas 3 as str."""
    path = tmp_path / "record"
    dates = pd.date_range("2025-01-01", periods=2)
    first, second = (
        Components(
            np.ones((1, 2, 1)),
            axes=("sample", "time", "component"),
            components=[name],
            dates=dates,
            static=pd.DataFrame(
                {"city": [name], "size": [2]}, index=[name], dtype=object
            ).assign(city=[name]),
        )
        for name in ("north", "south")
    )
    first.save(path)
    static = [None, {"city": ["object", ["north"]], "size": ["object", [2]]}]
    _modify(path, field="static", value=static)
    joined = Components.concat(
        [Components.load(path), second], axis="component"
    )
    assert joined.static["city"].tolist() == ["north", "south"]
    assert joined.static["size"].dtype == object


@pytest.mark.parametrize(
    "offset,block",
    [
        (0, struct.pack("<q", -(2**63))),
        (16, struct.pack("<q", 0)),
        (48, struct.pack("<d", np.inf)),
    ],
)
def test_rechecks_dates_releases_and_values(tmp_path, offset, block):
    path = tmp_path / "record"
    _paths().save(path)
    _modify(path, binary=(offset, block))
    with pytest.raises(ValueError, match="archive"):
        Components.load(path)


def test_marginal_statistics_preserve_labels_and_releases():
    paths = _paths()
    data = paths.to_array()
    for result, expected in (
        (paths.min(), data.min(axis=2)),
        (paths.max(), data.max(axis=2)),
        (paths.median(), np.median(data, axis=2)),
        (paths.std(), data.std(axis=2)),
        (paths.var(ddof=1), data.var(axis=2, ddof=1)),
        (paths.probability_above(4), (data > 4).mean(axis=2)),
        (paths.probability_above(4, inclusive=True), (data >= 4).mean(axis=2)),
    ):
        _assert_labels(result, paths)
        assert result.shape == (2, 2, 1)
        np.testing.assert_allclose(result.to_array()[:, :, 0], expected)


def test_medians_and_identical_draws_at_numeric_limits():
    high = np.finfo(float).max
    data = [[[-high, high], [high, high]]]
    paths = Components(data, dates=["2022-01-01"], components=["a", "b"])
    np.testing.assert_array_equal(paths.median().to_array(), [[[0], [high]]])
    identical = Components([[[0.1] * 3]], dates=["2022-01-01"])
    assert identical.var().to_array().item() == 0
    with pytest.raises(ValueError, match="Threshold"):
        identical.probability_above(10**400)


def test_standard_deviation_avoids_intermediate_overflow():
    paths = Components([[[-1e300, 1e300]]], dates=["2022-01-01"])
    assert paths.std().to_array().item() == 1e300
    with pytest.raises(ValueError, match="finite"):
        paths.var()
    assert paths.min().std().to_array().item() == 0


@pytest.mark.parametrize("ddof", [-1, True, 1.0, 3, np.timedelta64(1, "s")])
def test_bad_ddof(ddof):
    with pytest.raises(ValueError, match="ddof"):
        _paths().std(ddof=ddof)


@pytest.mark.parametrize(
    "threshold", [True, np.inf, np.nan, "2", [4], 2**53 + 1]
)
def test_bad_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        _paths().probability_above(threshold)
    with pytest.raises(ValueError, match="inclusive"):
        _paths().probability_above(4, inclusive=1)
