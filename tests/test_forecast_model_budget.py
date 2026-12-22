# SPDX-License-Identifier: SUL-1.0
"""Row limits stored with a model, and local models that share one call."""

import numpy as np
import pandas as pd
import pytest

joblib = pytest.importorskip("joblib")
pytest.importorskip("sklearn")

# pylint: disable=wrong-import-position
from falak_ml import forecast
from falak_ml.forecast import _alike
from falak_ml.forecast import _local_backtest
from falak_ml.forecast import _ragged

_LIMIT = forecast.TrainingBudget(max_num_samples=60, seed=3)


def _panel(lengths=(60, 60, 45), seed=0):
    """Builds weekly patterns of different length that end together."""
    noise = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=max(lengths))
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": f"s{index}",
                    "ds": dates[-size:],
                    "y": 10 * index
                    + np.arange(size) % 7
                    + noise.normal(0, 0.3, size),
                }
            )
            for index, size in enumerate(lengths)
        ],
        ignore_index=True,
    )


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_every_route_trains_on_the_limited_rows(strategy):
    data = _panel((60, 60, 60))
    limited = forecast.regression(strategy=strategy, training_budget=_LIMIT)
    full = forecast.regression(strategy=strategy)
    fitted = forecast.fit_regression(data, limited, horizon=3)
    explicit = forecast.fit_regression(
        data, full, horizon=3, training_budget=_LIMIT
    )
    assert set(fitted.training_rows) == {60}
    expected = explicit.predict()["prediction"].to_numpy()
    assert np.array_equal(fitted.predict()["prediction"], expected)

    ran = forecast.run(data, {"a": limited}, horizon=3, windows=1)
    direct = ran.future.query("model == 'a'")["prediction"].to_numpy()
    assert np.allclose(direct, expected, atol=1e-9)
    rows = forecast.predict_staggered(data, limited, horizon=3)
    assert np.allclose(rows["prediction"], expected, atol=1e-9)
    free = forecast.fit_regression(data, full, horizon=3).predict()
    assert not np.allclose(free["prediction"], expected)


def test_saved_predictor_keeps_the_limit(tmp_path):
    data = _panel()
    model = forecast.model("ridge", training_budget=_LIMIT)
    fitted = forecast.Predictor(3).fit(data, {"small": model}, windows=2)
    fitted.save(tmp_path / "model")
    again = forecast.Predictor.load(tmp_path / "model")
    pd.testing.assert_frame_equal(again.predict(), fitted.predict())
    later = data.groupby("unique_id").tail(3)
    later = later.assign(ds=later["ds"] + pd.Timedelta(3, "D"))
    changed = [p.update(later, refit=True).predict() for p in (fitted, again)]
    pd.testing.assert_frame_equal(*changed)


def test_the_limit_must_be_a_budget():
    with pytest.raises(TypeError, match="TrainingBudget"):
        forecast.regression(training_budget=100)


@pytest.mark.parametrize("name", ["naive", "ets", "auto_theta", "croston_sba"])
def test_similar_series_share_calls_without_changing_forecasts(
    name, monkeypatch
):
    data = _panel((60, 45, 60, 60, 45)).assign(y=lambda rows: rows["y"].abs())
    calls = []
    inner = forecast.model(name)
    encode = _local_backtest.errors.call

    def counted(stage, function, history, future, **options):
        calls.append(tuple(history["unique_id"].unique()))
        return encode(stage, function, history, future, **options)

    monkeypatch.setattr(_local_backtest.errors, "call", counted)
    options = dict(
        horizon=5, freq="D", known=(), windows=2, step=None, cutoffs=None
    )
    shared = _local_backtest.backtest(data, inner, **options)
    assert sorted(calls) == [("s0", "s2", "s3")] * 2 + [("s1", "s4")] * 2
    monkeypatch.setattr(
        _alike,
        "groups",
        lambda rows, *_: [[key] for key in rows["unique_id"].unique()],
    )
    alone = _local_backtest.backtest(data, inner, **options)
    pd.testing.assert_frame_equal(shared, alone)


def test_late_values_keep_a_series_apart():
    data = _panel((40, 40, 40))
    late = data["ds"] + pd.Timedelta(23, "h")
    slow = (data["unique_id"] == "s1") & (data["ds"] == data["ds"].max())
    data["available_at"] = late.where(~slow, late + pd.Timedelta(3, "D"))
    frame, _ = _ragged.checked_history(data, "D", (), (), (), ())
    requests = frame[frame["n_train"] == 30]
    assert _alike.groups(frame, requests) == [["s0", "s2"], ["s1"]]


def test_keeping_the_blend_changes_no_forecast():
    data = _panel((90, 90, 90))
    options = dict(preset="medium_quality", windows=3, calibration_windows=3)
    full, short = (
        forecast.Predictor(3).fit(data, **options, keep=keep)
        for keep in ("all", "blend")
    )
    pd.testing.assert_frame_equal(
        short.predict_intervals(), full.predict_intervals()
    )
    names = ["model", "mae"]
    assert short.leaderboard()[names].equals(full.leaderboard()[names])
    unused = set(full.model_names) - set(short.model_names)
    assert unused
    with pytest.raises(ValueError, match="Unknown model"):
        short.predict(model=unused.pop())
    with pytest.raises(ValueError, match="keep accepts"):
        forecast.Predictor(3).fit(data, keep="best")


def _broken(train, future):
    """Stands for a model that cannot fit this table."""
    raise ValueError("no fit")


@pytest.mark.parametrize(
    ("more", "options"),
    [
        ({"broken": _broken}, {"windows": 3, "on_error": "skip"}),
        ({}, {"windows": (2, 2)}),
    ],
)
def test_a_saved_blend_opens_with_all_scores(tmp_path, more, options):
    data = _panel((90, 90, 90))
    predictor = forecast.Predictor(3)
    models = predictor.candidates(data, preset="medium_quality", windows=4)
    predictor.fit(
        data,
        {**models, **more},
        calibration_windows=2,
        keep="blend",
        **options,
    )
    predictor.save(tmp_path / "model")
    loaded = forecast.Predictor.load(tmp_path / "model")
    assert set(loaded.model_names) < set(predictor.leaderboard()["model"])
    pd.testing.assert_frame_equal(
        loaded.predict_intervals(), predictor.predict_intervals()
    )
    pd.testing.assert_frame_equal(loaded.leaderboard(), predictor.leaderboard())


def test_a_forest_repeats_itself_on_any_number_of_processors():
    data = _panel((90, 90, 90))
    model = forecast.Predictor(3).candidates(data, preset="balanced")
    trees = {"trees": model["extra_trees"]}
    assert trees["trees"].training_budget.max_num_samples == 100_000
    alone = forecast.Predictor(3).fit(data, trees, windows=2)
    with joblib.parallel_config(backend="threading", n_jobs=3):
        shared = forecast.Predictor(3).fit(data, trees, windows=2)
        assert shared.predict().equals(alone.predict())
