# SPDX-License-Identifier: SUL-1.0
"""Predictors on whole-number time steps."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_DAY = pd.Timedelta(1, "D")


def _panel(start=5, step=2, count=40, names=("a", "b")):
    """Builds trends that rise by one and two units per step."""
    noise = np.random.default_rng(0)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": np.arange(count) * step + start,
                    "y": np.arange(count) * slope + noise.normal(size=count),
                }
            )
            for slope, name in enumerate(names, start=1)
        ],
        ignore_index=True,
    )


def _next(origin, step=2, names=("a", "b")):
    """Builds the outcomes of the next three periods."""
    return pd.DataFrame(
        {
            "unique_id": np.repeat(names, 3),
            "ds": np.tile(origin + step * np.arange(3), len(names)),
            "y": np.arange(3.0 * len(names)),
        }
    )


def test_matches_the_same_panel_on_dates():
    data = _panel()
    days = pd.to_timedelta((data["ds"] - 5) // 2, unit="D")
    dated = data.assign(ds=pd.Timestamp("2024-01-01") + days)
    steps = forecast.Predictor(3, freq=2)
    options = dict(windows=2, calibration_windows=5)
    models = steps.candidates(data, preset="fast", **options)
    steps.fit(data, models, **options)
    dates = forecast.Predictor(3).fit(dated, models, **options)

    assert steps.origin == 85
    assert steps.input_schema["freq"] == 2
    future = steps.make_future_dataframe()
    assert future["ds"].tolist() == [85, 87, 89] * 2
    for name in ("predict", "predict_intervals", "predict_quantiles"):
        actual, expected = (getattr(p, name)() for p in (steps, dates))
        shared = actual.columns.drop(["ds", "origin"])
        pd.testing.assert_frame_equal(actual[shared], expected[shared])
        assert actual["origin"].eq(85).all()
    pd.testing.assert_frame_equal(steps.leaderboard(), dates.leaderboard())
    rows = steps.validation_predictions()
    assert sorted(rows["origin"].unique()) == [43, 49]
    assert rows["train_end"].equals(rows["origin"] - 2)


@pytest.mark.parametrize("metric", ["mase", "rmsse"])
def test_steps_can_be_scored_against_the_season(metric, tmp_path):
    data = _panel()
    predictor = forecast.Predictor(3, freq=2, metric=metric, metric_period=1)
    options = {"windows": 2, "ensemble_size": 1}
    models = predictor.candidates(data, preset="fast", windows=2)
    predictor.fit(data, models, **options)
    board = predictor.leaderboard()
    days = pd.to_timedelta((data["ds"] - 5) // 2, unit="D")
    dated = data.assign(ds=pd.Timestamp("2024-01-01") + days)
    dates = forecast.Predictor(3, metric=metric, metric_period=1)
    dates.fit(dated, models, **options)
    pd.testing.assert_frame_equal(board, dates.leaderboard())
    predictor.save(tmp_path / "steps.falak", data_only=True)
    loaded = forecast.Predictor.load(tmp_path / "steps.falak")
    pd.testing.assert_frame_equal(loaded.leaderboard(), board)


def test_update_transfer_and_archive(tmp_path):
    data = _panel()
    predictor = forecast.Predictor(3, freq=2).fit(data, preset="fast")
    path = tmp_path / "steps.falak"
    predictor.save(path, data_only=True)
    loaded = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(loaded.predict(), predictor.predict())

    with forecast.PredictorStore(path) as store:
        assert store.persist() and store.origin == 85
        pd.testing.assert_frame_equal(store.predict(), predictor.predict())
        assert store.make_future_dataframe()["ds"].max() == 89

    actuals = _next(85)
    assert loaded.evaluate(actuals)["n"].eq(6).all()
    assert loaded.update(actuals, refit=True) is loaded
    assert (loaded.origin, predictor.origin) == (91, 85)
    moved = predictor.transfer(_panel(101, names=("c",)))
    assert moved.predict()["ds"].tolist() == [181, 183, 185]
    assert predictor.predict()["ds"].min() == 85


@pytest.mark.parametrize("metric", ["mase", "rmsse"])
def test_scaled_metrics_match_dates_and_reopen(tmp_path, metric):
    data = _panel(start=0, step=1)
    dated = data.assign(ds=pd.Timestamp("2025-01-01") + data["ds"].mul(_DAY))
    steps = forecast.Predictor(3, freq=1, metric=metric, metric_period=7)
    steps.fit(data, preset="fast", exclude=["seasonal"], windows=2)
    dates = forecast.Predictor(3, metric=metric).fit(
        dated, steps.candidates(data, preset="fast"), windows=2
    )
    board = steps.leaderboard()
    pd.testing.assert_frame_equal(board, dates.leaderboard())
    path = tmp_path / "steps.falak"
    steps.save(path, data_only=True)
    loaded = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(loaded.leaderboard(), board)
    older = tmp_path / "older.falak"
    with zipfile.ZipFile(path) as bundle, zipfile.ZipFile(older, "w") as copy:
        for name in bundle.namelist():
            content = bundle.read(name)
            if name == "predictor.json":
                manifest = json.loads(content)
                del manifest["config"]["objective"]["scales"]
                content = json.dumps(manifest)
            copy.writestr(name, content)
    loaded = forecast.Predictor.load(older)
    pd.testing.assert_frame_equal(loaded.leaderboard(), board)
    # Ten times larger series have ten times larger errors and scales.
    names = {"a": "c", "b": "d"}
    larger = data.assign(y=data["y"] * 10).replace({"unique_id": names})
    moved = steps.transfer(larger)
    scores = steps.evaluate(_next(40, step=1))
    larger = _next(40, step=1, names=("c", "d"))
    larger["y"] *= 10
    assert moved.evaluate(larger).loc[0, metric] == pytest.approx(
        scores.loc[0, metric]
    )


def test_infers_steps_and_reads_text(tmp_path):
    data = _panel(count=30).assign(price=1.5)
    data["price"] += data["y"]
    predictor = forecast.Predictor.from_history(data, 2)
    assert predictor.input_schema["freq"] == 2
    assert predictor.input_schema["past"] == ("price",)
    path = tmp_path / "steps.csv"
    data.to_csv(path, index=False)
    text = forecast.Predictor.from_history(path, 2)
    assert text.input_schema == predictor.input_schema
    cutoffs = pd.DataFrame(
        {"unique_id": ["a", "b"] * 2, "origin": [51, 51, 57, 57]}
    )
    predictor.fit(data, preset="fast", cutoffs=cutoffs)
    text.fit(path, preset="fast", cutoffs=[51, 57])
    pd.testing.assert_frame_equal(text.predict(), predictor.predict())
    with pytest.raises(ValueError, match="no series has two time steps"):
        forecast.Predictor.from_history(data.iloc[[0, 30]], 2)


def test_gaps_and_errors_use_the_original_labels():
    data = _panel()
    broken = data.drop(10)
    with pytest.raises(ValueError, match="No row for 25. List"):
        forecast.Predictor(3, freq=2).fit(broken, preset="fast")
    predictor = forecast.Predictor(3, freq=2, max_gap=1)
    predictor.fit(broken, preset="fast")
    assert predictor.filled["ds"].tolist() == [25]
    with pytest.raises(ValueError, match="off the step grid"):
        predictor.update(_next(86))
    with pytest.raises(ValueError, match="must start at 85"):
        predictor.update(_next(83))
    with pytest.raises(ValueError, match="pass freq=1 to Predictor"):
        forecast.Predictor(3).fit(data, preset="fast")
    with pytest.raises(ValueError, match="integer labels"):
        predictor.fit(data.assign(ds=data["ds"] + 0.5), preset="fast")
