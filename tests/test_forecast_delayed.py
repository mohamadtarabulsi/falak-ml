# SPDX-License-Identifier: SUL-1.0
"""Checks saved issue-time forecasts against a fresh historical replay."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.delayed import DelayedPredictor, fit_delayed
from falak_ml.forecast.regression import regression
from falak_ml.forecast.staggered import (
    backtest_staggered,
    predict_staggered,
)

_ORIGIN = pd.Timestamp("2024-02-20")
_DAY = pd.Timedelta(1, "D")


def _history():
    """Builds two series with different publication delays."""
    dates = pd.date_range("2024-01-01", periods=50)
    data = pd.DataFrame({"ds": dates, "y": np.arange(50, dtype=float)})
    return pd.concat(
        [
            data.assign(unique_id="a", available_at=dates + _DAY),
            data.assign(unique_id="b", available_at=dates, y=2 * data.y + 1),
        ],
        ignore_index=True,
    )


def _recipe(strategy):
    return regression(
        lags=(1, 2),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
        strategy=strategy,
    )


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_saved_bridge_matches_historical_issue(tmp_path, strategy):
    """The last label of a is published exactly at issue time."""
    data = _history()
    model = _recipe(strategy)
    expected = predict_staggered(data, model, horizon=2)
    data.loc[49, "y"] = np.nan
    predictor = fit_delayed(
        data.sample(frac=1, random_state=7), model, origin=_ORIGIN, horizon=2
    )
    assert predictor.horizon == 2
    assert predictor.origin == _ORIGIN
    report = predictor.releases()
    assert report.unique_id.tolist() == ["a", "b"]
    assert report.bridge.tolist() == [1, 0]
    assert report.n_train.tolist() == [49, 50]
    assert report.train_end.tolist() == [_ORIGIN - 2 * _DAY, _ORIGIN - _DAY]
    pd.testing.assert_frame_equal(expected, predictor.predict())

    path = tmp_path / "forecast.falak"
    predictor.save(path)
    restored = DelayedPredictor.load(path)
    pd.testing.assert_frame_equal(expected, restored.predict())
    pd.testing.assert_frame_equal(
        backtest_staggered(data.drop(index=49), model, horizon=2, windows=2),
        restored.backtest(windows=2),
    )
    future = restored.make_future_dataframe()
    assert len(future) == (5 if strategy == "recursive" else 4)
    assert restored.get_missing_future(future).empty
    pd.testing.assert_frame_equal(
        future.head(1), restored.get_missing_future(future.iloc[1:])
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_unreleased_tail_cannot_affect_fit_or_save(tmp_path, strategy):
    """An earlier pending row also blocks later rows published out of order."""
    data = _history()
    data["store"] = data.unique_id
    data["price"] = data.ds.dt.day
    data["known_at"] = data.ds - 5 * _DAY
    data["count"] = data.y + 10
    data["weight"] = data.y + 1
    data["size"] = 10
    data.loc[48, "available_at"] = _ORIGIN + _DAY
    data.loc[49, "available_at"] = _ORIGIN - _DAY
    model = _recipe(strategy)
    options = dict(
        origin=_ORIGIN,
        horizon=2,
        known=["price"],
        static=["size"],
        categorical=["store"],
        past=["count"],
        sample_weight="weight",
        known_by_horizon={2: ()},
    )
    baseline = fit_delayed(data.drop(index=[48, 49]), model, **options)
    data.loc[48:49, ["y", "count", "size", "price", "weight"]] = -987654321
    data.loc[48:49, "store"] = "unreleased"
    data.loc[48:49, "known_at"] = pd.NaT
    predictor = fit_delayed(data, model, **options)
    assert predictor.releases().bridge.tolist() == [2, 0]
    future = predictor.make_future_dataframe().assign(
        price=7.0, known_at=_ORIGIN - pd.Timedelta(1, "s")
    )
    future.loc[future.ds > _ORIGIN, "price"] = np.nan
    expected = baseline.predict(future=future)
    pd.testing.assert_frame_equal(expected, predictor.predict(future=future))
    path = tmp_path / "forecast"
    predictor.save(path)
    assert b"unreleased" not in path.read_bytes()
    assert b"-987654321" not in path.read_bytes()
    restored = DelayedPredictor.load(path)
    pd.testing.assert_frame_equal(expected, restored.predict(future=future))
    with pytest.raises(ValueError, match="known_at"):
        restored.predict(future=future.assign(known_at=_ORIGIN))
    with pytest.raises(ValueError, match="No row for a on"):
        restored.predict(future=future.loc[future.unique_id == "b"])
    with pytest.raises(ValueError, match="y"):
        restored.predict(future=future.assign(y=0))


def test_recursive_bridge_requires_as_of_features(tmp_path):
    """Recursive simulation needs known inputs even for pending periods."""
    data = _history()
    data["promo"] = 1.0
    data["known_at"] = data.ds - 3 * _DAY
    recipe = _recipe("recursive")
    predictor = fit_delayed(data, recipe, known=["promo"], origin=_ORIGIN)
    future = predictor.make_future_dataframe().assign(
        promo=1.0, known_at=_ORIGIN - pd.Timedelta(1, "h")
    )
    assert future.ds.min() == _ORIGIN - _DAY
    with pytest.raises(ValueError):
        predictor.predict(future=future[future.ds >= _ORIGIN])
    expected = predictor.predict(future=future)
    path = tmp_path / "forecast"
    predictor.save(path)
    restored = DelayedPredictor.load(path)
    pd.testing.assert_frame_equal(expected, restored.predict(future=future))
    future.loc[future.ds < _ORIGIN, "known_at"] = _ORIGIN
    with pytest.raises(ValueError, match="known_at"):
        restored.predict(future=future)


def test_update_replays_contiguous_releases(tmp_path):
    """A later issue includes newly released rows without revising history."""
    data = _history()
    model = _recipe("direct")
    predictor = fit_delayed(data, model, origin=_ORIGIN)
    path = tmp_path / "predictor"
    predictor.save(path)
    restored = DelayedPredictor.load(path)
    old = restored.predict()
    new = data.iloc[[49]]
    for invalid, origin, message in [
        (new, _ORIGIN, "advance"),
        (new.assign(unique_id="c"), _ORIGIN + _DAY, "fitted IDs"),
        (new.assign(ds=_ORIGIN), _ORIGIN + _DAY, "contiguous"),
        (data.iloc[[48]].assign(y=0), _ORIGIN + _DAY, "same available_at"),
    ]:
        with pytest.raises(ValueError, match=message):
            restored.update(invalid, origin=origin)
        pd.testing.assert_frame_equal(old, restored.predict())
    assert restored.update(new, origin=_ORIGIN + _DAY) is restored
    expected = fit_delayed(data, model, origin=_ORIGIN + _DAY)
    pd.testing.assert_frame_equal(expected.predict(), restored.predict())
    assert restored.releases().bridge.tolist() == [1, 1]
    restored.save(path)
    reloaded = DelayedPredictor.load(path)
    pd.testing.assert_frame_equal(expected.predict(), reloaded.predict())


def test_update_reads_numbers_in_a_file(tmp_path):
    """The text of a CSV file counts as numbers, also for repeated rows."""
    data = _history()
    model = _recipe("direct")
    want = fit_delayed(data, model, origin=_ORIGIN + _DAY).predict()
    for rows in (data.iloc[[49]], data):
        predictor = fit_delayed(data, model, origin=_ORIGIN)
        rows.to_csv(tmp_path / "sales.csv", index=False)
        predictor.update(tmp_path / "sales.csv", origin=_ORIGIN + _DAY)
        pd.testing.assert_frame_equal(predictor.predict(), want)
    (tmp_path / "sales.csv").write_text(
        "unique_id,ds,y,available_at\na,2024-02-19,twelve,2024-02-20\n"
    )
    predictor = fit_delayed(data, model, origin=_ORIGIN)
    with pytest.raises(ValueError, match="y requires .* not 'twelve'"):
        predictor.update(tmp_path / "sales.csv", origin=_ORIGIN + _DAY)


def test_invalid_history_or_issue():
    """Checks label release chronology, feature availability and calendars."""
    data = _history()
    fit_delayed(data, origin=_ORIGIN)
    for invalid, message in [
        (data.drop(columns="available_at"), "available_at"),
        (data.assign(available_at=data.ds - _DAY), "ds <= available_at"),
        (data.assign(available_at=_ORIGIN), "released observations"),
        (data.drop(index=20), "contiguous"),
        (data.head(2), "Insufficient"),
    ]:
        with pytest.raises(ValueError, match=message):
            fit_delayed(invalid, origin=_ORIGIN)
    with pytest.raises(ValueError, match="strictly before"):
        fit_delayed(data, origin=_ORIGIN - _DAY)
    with pytest.raises(ValueError, match="grid"):
        fit_delayed(data, origin=_ORIGIN + pd.Timedelta(1, "h"))
    with pytest.raises(TypeError, match="regression"):
        fit_delayed(data, object(), origin=_ORIGIN)
    with pytest.raises(ValueError, match="direct or stacked"):
        fit_delayed(
            data.assign(x=1), _recipe("recursive"), past=["x"], origin=_ORIGIN
        )
    with pytest.raises(ValueError, match="known_at"):
        fit_delayed(
            data.assign(x=1, known_at=_ORIGIN), known=["x"], origin=_ORIGIN
        )


def test_rejects_mismatched_archive(tmp_path):
    """The fitted members and retained release dates must agree on load."""
    path = tmp_path / "saved"
    fit_delayed(_history(), origin=_ORIGIN).save(path)
    with zipfile.ZipFile(path) as bundle:
        contents = {name: bundle.read(name) for name in bundle.namelist()}
    manifest = json.loads(contents["delayed.json"])
    for changes in [
        {"0.model": contents["1.model"]},
        {"delayed.json": json.dumps(dict(manifest, format="unknown"))},
        {"delayed.json": json.dumps(dict(manifest, origin="2024-02-21"))},
        {"delayed.json": json.dumps(dict(manifest, options={}))},
        {"extra.model": b""},
    ]:
        with zipfile.ZipFile(path, "w") as bundle:
            for name, entry in (contents | changes).items():
                bundle.writestr(name, entry)
        with pytest.raises(ValueError, match="Invalid predictor archive"):
            DelayedPredictor.load(path)
