# SPDX-License-Identifier: SUL-1.0
"""Exercises frozen ensemble archives, stale releases and invalid routing."""

import dataclasses
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast import _layered_archive as archive

_HIDDEN = 193748.51
_MAGIC = b"FALAK-LAYERS\x01"


def _quantiles(history, future, *, freq):
    assert freq == "D"
    return pd.concat(
        [
            future.assign(prediction=history.y.iloc[-1] + q, quantile=q)
            for q in (0.1, 0.5, 0.9)
        ]
    )


def _flat(history, future, *, freq):
    return _quantiles(history, future, freq=freq).assign(prediction=2.0)


def _delay(past, future):
    rows = past.copy()
    delayed = rows.ds == rows.ds.max()
    rows.loc[delayed, "available_at"] = future.origin.min()
    rows.loc[delayed, "actual"] = _HIDDEN
    return rows


@pytest.fixture(scope="module", name="snapshots")
def _snapshots(tmp_path_factory):
    data = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=40),
            "y": np.arange(40.0) % 5,
        }
    )
    run = forecast.run(
        data,
        {"weekly": forecast.seasonal(7), "last": forecast.seasonal(1)},
        horizon=2,
        windows=11,
        level=None,
    )
    points = forecast.layered_ensemble(
        dataclasses.replace(run, backtest=_delay(run.backtest, run.future)),
        direction=True,
    )
    models = {"flat": _flat, "recent": _quantiles}
    past = forecast.probabilistic(data, models, horizon=2, windows=11, step=1)
    future = forecast.probabilistic(data, models, horizon=2)
    quantiles = forecast.layered_quantiles(_delay(past, future), future)
    root = tmp_path_factory.mktemp("layers")
    results = {}
    for model, forecasts in ((points, run.future), (quantiles, future)):
        path = root / type(model).__name__
        model.save(path)
        results[type(model)] = model, forecasts, path
    return results


@pytest.mark.parametrize(
    "kind", [forecast.LayeredEnsemble, forecast.LayeredQuantiles]
)
def test_replays_reports_and_predicts_without_refit(
    kind, snapshots, monkeypatch, tmp_path
):
    def fail(*args, **kwargs):
        raise AssertionError("Unexpected fit")

    monkeypatch.setattr(linear_model.Ridge, "fit", fail)
    original, future, path = snapshots[kind]
    assert str(_HIDDEN).encode() not in path.read_bytes()
    restored = kind.load(path)
    for field in dataclasses.fields(original):
        if field.name.startswith("_"):
            continue
        left, right = getattr(restored, field.name), getattr(
            original, field.name
        )
        if isinstance(left, pd.DataFrame):
            pd.testing.assert_frame_equal(left, right, check_exact=True)
        else:
            assert left == right
    pd.testing.assert_frame_equal(restored.apply(future), original.future)
    changed = future.assign(prediction=future.prediction + 1)
    pd.testing.assert_frame_equal(
        restored.apply(changed), original.apply(changed)
    )
    saved = tmp_path / "again"
    restored.save(saved)
    assert saved.read_bytes() == path.read_bytes()


def _read(path):
    return json.loads(path.read_bytes()[len(_MAGIC) + 32 :])


def _write(data, out):
    blob = json.dumps(data, separators=(",", ":")).encode()
    out.write_bytes(_MAGIC + hashlib.sha256(blob).digest() + blob)


def _mutate(path, changes, out):
    """Simulates a malformed but properly checksummed archive."""
    data = _read(path)
    for route, value in changes:
        node = data
        for key in route[:-1]:
            node = node[key]
        node[route[-1]] = value
    _write(data, out)


def test_opens_files_without_series_sizes(snapshots, tmp_path):
    original, future, path = snapshots[forecast.LayeredEnsemble]
    data = _read(path)
    for _, group in data["groups"]:
        # One series has size one, so its older fit is the same regression.
        assert group.pop("sizes") == [1.0] and group.pop("unit") > 0
        assert group.pop("series") == ["series"]
    older = tmp_path / "older"
    _write(data, older)
    restored = forecast.LayeredEnsemble.load(older)
    changed = future.assign(prediction=future.prediction + 1)
    pd.testing.assert_frame_equal(
        restored.apply(changed), original.apply(changed)
    )
    again = tmp_path / "again"
    restored.save(again, data_only=True)
    assert again.read_bytes() == older.read_bytes()


def test_restores_the_size_of_every_series(tmp_path):
    days = pd.date_range("2025-01-01", periods=40)
    values = np.arange(40.0) % 5
    data = pd.concat(
        pd.DataFrame({"unique_id": name, "ds": days, "y": size * values})
        for name, size in {"a": 1, "b": 900}.items()
    )
    models = {"weekly": forecast.seasonal(7), "last": forecast.seasonal(1)}
    run = forecast.run(data, models, horizon=2, windows=11, level=None)
    original = forecast.layered_ensemble(run)
    original.save(tmp_path / "sizes", data_only=True)
    restored = forecast.LayeredEnsemble.load(tmp_path / "sizes")
    pd.testing.assert_frame_equal(restored.backtest, original.backtest)
    moved = run.future.replace({"unique_id": {"a": "b", "b": "new"}})
    pd.testing.assert_frame_equal(restored.apply(moved), original.apply(moved))


@pytest.mark.parametrize(
    ("route", "value"),
    [
        (("windows",), [True, 2]),
        (("objective", "metric"), "unknown"),
        (("objective", "horizon_weight"), [1]),
        (("inputs", -1), "unknown"),
        (("by",), ["unknown"]),
        (("groups",), []),
        (("groups", 0, 0, 0), True),
        (("groups", 1, 0, 0), 1),
        (("groups", 1, 1, "first"), [0, 0]),
        (("groups", 1, 1, "second", 0), -1),
        (("groups", 1, 1, "coefficient", 0), float("inf")),
        (("groups", 1, 1, "scale", 0), 0),
        (("groups", 1, 1, "scale", 0), 10**400),
        (("panel", "rows", 0, 1), 3),
        (("groups", 1, 1, "variance", 0), -1),
        (("groups", 1, 1, "count"), True),
        (("groups", 1, 1, "count"), 1),
        (("groups", 1, 1, "sizes", 0), -1),
        (("groups", 1, 1, "series"), []),
        (("groups", 1, 1, "unit"), 0),
        (("panel", "names", 0), "layered"),
        (("panel", "rows"), []),
        (("panel", "rows", 0), []),
        (("panel", "rows", 0, 0), None),
        (("panel", "rows", 0, 0), "2025-01-01T00:00:00Z"),
        (("panel", "rows", 0, 1), 1.0),
        (("panel", "rows", 0, 2), True),
        (("panel", "rows", 0, 4), 100000),
        (("panel", "rows", 0, 5), None),
        (("panel", "rows", -3, 5), _HIDDEN),
        (("panel", "points"), []),
        (("panel", "points", 0), []),
        (("panel", "points", 0, 0), "0.3"),
        (("panel", "units", 0), "bad"),
        (("extra",), 0),
    ],
)
def test_rejects_inconsistent_point_snapshot(snapshots, route, value, tmp_path):
    kind = forecast.LayeredEnsemble
    path = tmp_path / "invalid"
    _mutate(snapshots[kind][2], [(route, value)], path)
    with pytest.raises(ValueError):
        kind.load(path)


@pytest.mark.parametrize(
    ("route", "value"),
    [
        (("levels",), [0.5, 0.5, 0.9]),
        (("windows",), [1, 2, 3]),
        (("panel", "points", 0), []),
        (("panel", "points", 0, 0, 0), 1000),
        (("first", "inputs", 0), "missing"),
        (("second", "inputs", -1), "missing"),
        (("first", "groups", 0, 1, "layer_mean"), [1, 0]),
        (("first", "groups", 0, 1, "layer_linear"), [2, -1]),
        (("second", "groups", 0, 1, "layered"), [0.1] * 6),
    ],
)
def test_rejects_invalid_quantile_snapshot(snapshots, route, value, tmp_path):
    kind = forecast.LayeredQuantiles
    path = tmp_path / "invalid"
    _mutate(snapshots[kind][2], [(route, value)], path)
    with pytest.raises(ValueError):
        kind.load(path)


def test_wrong_format_truncation_and_atomic_replacement(
    snapshots, tmp_path, monkeypatch
):
    model, _, original = snapshots[forecast.LayeredEnsemble]
    path = tmp_path / "bad"
    with pytest.raises(ValueError):
        forecast.LayeredQuantiles.load(original)
    path.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="format"):
        model.load(path)
    truncated = original.read_bytes()[:-1]
    path.write_bytes(truncated)
    with pytest.raises(ValueError, match="checksum"):
        model.load(path)
    monkeypatch.setattr(archive, "_LIMIT", 1)
    with pytest.raises(ValueError, match="64 MiB"):
        model.save(path, data_only=True)
    assert path.read_bytes() == truncated


def test_replays_pooled_custom_ranking(tmp_path):
    run = forecast.run(
        "examples/daily.csv",
        {"weekly": forecast.seasonal(7), "last": forecast.seasonal(1)},
        horizon=2,
        windows=8,
        level=None,
    )
    original = forecast.layered_ensemble(
        run, metric=forecast.Ranking(direction=0.7), by=()
    )
    path = tmp_path / "ranked"
    original.save(path)
    restored = forecast.LayeredEnsemble.load(path)
    pd.testing.assert_frame_equal(original.leaderboard, restored.leaderboard)
    pd.testing.assert_frame_equal(original.future, restored.apply(run.future))
