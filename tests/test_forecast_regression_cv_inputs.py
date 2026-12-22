# SPDX-License-Identifier: SUL-1.0
"""Verifies weighted and lead-specific training on each rolling fold."""

import numpy as np
import pandas as pd
import pytest
from sklearn import dummy

from falak_ml import forecast


def _sample(delay=0):
    """Includes non-unique row indices and different weights across series."""
    dates = pd.date_range("2021-01-01", periods=35)
    rng = np.random.default_rng(11)
    parts = []
    for index in (1, 2):
        price = rng.uniform(1, 3, len(dates))
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": index,
                    "ds": dates,
                    "available_at": dates.shift(delay),
                    "known_at": dates.shift(-4),
                    "price": price,
                    "promo": rng.normal(size=len(dates)),
                    "cost": rng.uniform(0, index, len(dates)),
                    "y": 4 * price + rng.normal(size=len(dates)) + index,
                }
            )
        )
    return pd.concat(parts).sample(frac=1, random_state=7)


def _options(strategy="direct"):
    return dict(
        models={"m": forecast.regression(strategy=strategy)},
        windows=1,
        horizon=2,
        known=["price", "promo"],
        known_by_horizon={1: ["price"], 2: []},
        sample_weight="cost",
    )


@pytest.mark.parametrize("interval", [False, 2, True])
def test_periodic_weighted_fits_match_manual_averages(interval):
    data = _sample()
    model = forecast.regression(
        dummy.DummyRegressor(),
        strategy="direct",
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
    )
    run = forecast.regression_backtest(
        data,
        {"mean": model},
        horizon=3,
        windows=5,
        step=1,
        refit=interval,
        max_history=12,
        sample_weight="cost",
    )
    origins = run.predictions.origin.sort_values().unique()
    expected_fits = origins[:: interval or len(origins)]
    assert set(run.fitted.fold_origin) == set(expected_fits)
    for (origin, lead), frame in run.predictions.groupby(["origin", "horizon"]):
        last = max(t for t in expected_fits if t <= origin)
        history = data[data.ds < last].sort_values(["unique_id", "ds"])
        targets = history.groupby("unique_id").tail(12 - lead)
        expected = np.average(targets.y, weights=targets.cost)
        np.testing.assert_allclose(frame.prediction, expected)


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_lead_selection_and_weights_match_independent_fits(strategy):
    data = _sample()
    options = _options(strategy)
    options.update(windows=3, step=1)
    result = forecast.regression_backtest(data, **options)
    for origin, frame in result.predictions.groupby("origin"):
        fitted = forecast.fit_regression(
            data[data.ds < origin],
            options["models"]["m"],
            horizon=2,
            known=options["known"],
            known_by_horizon=options["known_by_horizon"],
            sample_weight="cost",
        )
        future = data[data.ds.isin(frame.ds.unique())].drop(
            columns=["y", "cost", "available_at"]
        )
        expected = fitted.predict(future=future)
        np.testing.assert_allclose(
            frame.sort_values(["unique_id", "ds"]).prediction,
            expected.prediction,
        )


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_delay_masks_unscored_steps_and_excluded_inputs(strategy):
    data = _sample(delay=2)
    options = _options(strategy)
    expected = forecast.regression_backtest(data, **options)
    origin = expected.predictions.origin.min()
    withheld = data.available_at >= origin
    data.loc[withheld, ["cost", "promo"]] = np.nan
    data.loc[withheld, "y"] = 1e10
    hidden = withheld & (data.ds != origin)
    data.loc[hidden, "known_at"] = pd.NaT
    data.loc[hidden, "price"] = np.nan
    actual = forecast.regression_backtest(data, **options)
    pd.testing.assert_frame_equal(actual.fitted, expected.fitted)
    np.testing.assert_array_equal(
        actual.predictions.prediction, expected.predictions.prediction
    )
    data.loc[data.ds == origin, "price"] += 10
    updated = forecast.regression_backtest(data, **options).predictions
    delta = updated.prediction - actual.predictions.prediction
    assert (delta[updated.horizon == 1].abs() > 1).all()
    assert (delta[updated.horizon == 2] == 0).all()


def test_scheduled_updates_ignore_weights_outside_fits():
    data = _sample(delay=1).query("unique_id == 1").drop(columns="unique_id")
    options = _options()
    options.update(windows=3, step=1, refit=False)
    expected = forecast.regression_backtest(data, **options)
    origin = expected.predictions.origin.min()
    data.loc[data.available_at >= origin, "cost"] = -1.0
    actual = forecast.regression_backtest(data, **options)
    pd.testing.assert_frame_equal(expected.predictions, actual.predictions)
    options.update(refit=2)
    with pytest.raises(ValueError, match="nonnegative"):
        forecast.regression_backtest(data, **options)


@pytest.mark.parametrize("offset", [0, -1])
def test_selected_releases_are_checked_in_history_and_at_forecast(offset):
    data = _sample()
    origin = data.ds.nlargest(3).min()
    late = pd.date_range(origin, periods=2, freq="-1D")[abs(offset)]
    data.loc[data.ds == late, "known_at"] = origin
    with pytest.raises(ValueError, match="strictly before origin"):
        forecast.regression_backtest(data, **_options())


def test_changing_bridge_requires_refit_for_lead_selections():
    data = _sample()
    first = data.ds.nlargest(5).min()
    data.loc[data.ds == first, "available_at"] = data.ds.max()
    options = _options()
    options.update(windows=2, step=1)
    with pytest.raises(ValueError, match="fresh fit"):
        forecast.regression_backtest(data, refit=False, **options)
    run = forecast.regression_backtest(data, **options)
    assert run.fitted.groupby("fold_origin").horizon.max().tolist() == [2, 3]


def test_lead_and_weight_configuration_validated():
    options = _options("recursive")
    with pytest.raises(ValueError, match="direct or stacked"):
        forecast.regression_backtest(_sample(), **options)
    options = _options()
    options.update(sample_weight="promo")
    with pytest.raises(ValueError, match="separate weight column"):
        forecast.regression_backtest(_sample(), **options)
