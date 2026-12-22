# SPDX-License-Identifier: SUL-1.0
"""Rolling fits compared with ordinary backtests and manual model updates."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.regression_cv import regression_backtest


def _sample(delay=0):
    dates = pd.date_range("2023-01-01", periods=56)
    rng = np.random.default_rng(477)
    parts = [
        pd.DataFrame(
            {
                "unique_id": key,
                "ds": dates,
                "available_at": dates.shift(delay),
                "price": rng.normal(size=len(dates)),
                "known_at": dates.shift(-3),
                "y": rng.uniform(low=1, high=5, size=len(dates)),
            }
        )
        for key in ("a", "b")
    ]
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("delay", [0, 2])
@pytest.mark.parametrize("strategy", ["direct", "recursive", "stacked"])
def test_refit_matches_backtest_including_delays(strategy, delay):
    data = _sample(delay).sample(frac=1, random_state=1)
    models = {"m": forecast.regression(strategy=strategy)}
    options = dict(horizon=3, windows=4, known=["price"], max_history=35)
    run = regression_backtest(data, models, **options)
    expected = forecast.backtest(data, models, **options)
    pd.testing.assert_frame_equal(run.predictions, expected)
    diagnostics = run.fitted
    assert diagnostics["model"].unique().tolist() == ["m"]
    assert diagnostics["fold_origin"].nunique() == 4
    assert diagnostics["horizon"].max() == (
        1 if strategy == "recursive" else 3 + delay
    )
    merged = diagnostics.merge(data, on=["unique_id", "ds"], how="left")
    assert (merged["available_at"] < merged["fold_origin"]).all()
    np.testing.assert_allclose(merged["actual"], merged["y"])


@pytest.mark.parametrize("interval", [False, 2])
def test_periodic_refits_use_every_released_observation(interval):
    data = _sample().drop(columns=["available_at", "price", "known_at"])
    model = forecast.regression()
    run = regression_backtest(
        data,
        {"m": model},
        horizon=3,
        windows=5,
        step=1,
        fitted=3,
        refit=interval,
    )
    assert run.fitted["fold_origin"].nunique() == (3 if interval else 1)
    assert set(run.fitted["horizon"]) == {1, 2, 3}
    state = None
    for index, (origin, frame) in enumerate(run.predictions.groupby("origin")):
        history = data[data.ds < origin]
        if state is None or (interval and index % interval == 0):
            state = forecast.fit_regression(history, model, horizon=3)
        else:
            state.update(history[history.ds >= state.origin])
        np.testing.assert_allclose(
            frame.sort_values(["unique_id", "ds"])["prediction"],
            state.predict()["prediction"],
        )


def test_frozen_delay_does_not_use_unreleased_labels():
    data = _sample(2)
    model = forecast.regression()
    options = dict(
        models={"m": model},
        horizon=3,
        windows=2,
        known=["price"],
        fitted=False,
        refit=False,
    )
    run = regression_backtest(data, **options)
    assert run.fitted.empty
    last = run.predictions["origin"].max()
    data.loc[data.available_at >= last, "y"] = 1e12
    changed = regression_backtest(data, **options)
    np.testing.assert_allclose(
        changed.predictions["prediction"], run.predictions["prediction"]
    )


def test_longer_delay_requires_more_direct_leads():
    data = _sample()
    data.loc[data.ds == data.ds.iloc[-4], "available_at"] = data.ds.max()
    with pytest.raises(ValueError, match="exceeds fitted"):
        regression_backtest(
            data,
            {"m": forecast.regression(strategy="direct")},
            horizon=3,
            windows=2,
            step=1,
            refit=False,
        )


def test_models_and_schedule_are_checked():
    with pytest.raises(TypeError, match="regression"):
        regression_backtest(
            _sample(), {"m": lambda: None}, horizon=2, windows=2
        )
    with pytest.raises(ValueError, match="refit"):
        regression_backtest(
            _sample(),
            {"m": forecast.regression()},
            horizon=2,
            windows=2,
            refit=0,
        )
