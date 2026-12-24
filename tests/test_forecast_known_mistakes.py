# SPDX-License-Identifier: SUL-1.0
"""Repeats public bug reports of other forecasting libraries on Falak ML.

The guide docs/gaps.md links each report and names the version it is about.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble
from sklearn import linear_model

from falak_ml import forecast


def _daily(values, name="a"):
    dates = pd.date_range("2026-01-01", periods=len(values))
    return pd.DataFrame({"unique_id": name, "ds": dates, "y": values})


def _line(**options):
    """A straight line that the input `trend` explains without any error."""
    data = _daily(np.arange(142.0)).assign(trend=np.arange(142.0))
    data.loc[140:, "y"] = np.nan
    model = forecast.regression(
        linear_model.LinearRegression(), lags=(1,), calendar=False, **options
    )
    return data, {"line": model}


@pytest.mark.parametrize("scale", [False, True])
def test_scaling_the_target_does_not_widen_ranges(scale):
    """MLForecast 733: ranges of 54 to 146 around a certain 100."""
    data, models = _line(scale=scale)
    result = forecast.run(
        data,
        models,
        horizon=2,
        windows=20,
        known=["trend"],
        level=0.8,
        ensemble=False,
    )
    future = result.future.query("model == 'line'")
    for column in ("prediction", "lower", "upper"):
        np.testing.assert_allclose(future[column], [140, 141])


def test_ranges_come_from_periods_the_model_has_not_seen():
    """MLForecast 805: 80% ranges that held 38% of the results.

    The values are noise, which a forest remembers from training. Errors on
    rows that it has seen are too small.
    """
    rng = np.random.default_rng(1)
    data = pd.concat(
        [_daily(rng.normal(size=140), f"s{number}") for number in range(20)]
    )
    forest = ensemble.RandomForestRegressor(20, random_state=0)
    model = forecast.regression(
        forest, lags=(1, 2, 3), windows=(), ewm=(), calendar=False
    )
    rows = forecast.backtest(
        data, {"forest": model}, horizon=1, windows=12, step=1, level=0.8
    ).dropna(subset=["lower"])
    assert len(rows) == 160
    assert rows.actual.between(rows.lower, rows.upper).mean() > 0.75


def test_a_repeated_future_row_is_an_error():
    """MLForecast 819: the second day got the input of the first one."""
    data, models = _line()
    data = pd.concat([data, data.iloc[[140]]])
    with pytest.raises(ValueError, match="2 rows for a on 2026-05-21"):
        forecast.predict(data, models, horizon=2, known=["trend"])


def test_a_backtest_repeats_the_forecast_of_each_date():
    """Darts 3436: a backtest counted positions from the end of the data."""
    rng = np.random.default_rng(2)
    data = _daily(rng.normal(size=100).cumsum())
    data["price"] = rng.normal(size=100)
    models = {"trees": forecast.regression(lags=(1, 7))}
    options = {"horizon": 2, "known": ["price"]}
    past = forecast.backtest(data, models, windows=4, step=5, **options)
    assert past.origin.nunique() == 4
    for origin, rows in past.groupby("origin"):
        known = data[data.ds <= rows.ds.max()].copy()
        known.loc[known.ds >= origin, "y"] = np.nan
        future = forecast.predict(known, models, **options)
        np.testing.assert_allclose(rows.prediction, future.prediction)


@pytest.mark.parametrize("role", ["past", "known"])
def test_a_hole_in_an_input_is_not_filled_with_later_values(role):
    """Darts 3426: a line was drawn from before the hole to after it."""
    rng = np.random.default_rng(3)
    price = rng.normal(size=100).cumsum()
    data = _daily(price + rng.normal(size=100)).assign(price=price)
    data.loc[88:91, "price"] = np.nan
    models = {"trees": forecast.regression(lags=(1, 2))}
    predictions = []
    for later in (0, 1000):
        changed = data.copy()
        changed.loc[92:, "price"] += later
        with pytest.warns(UserWarning, match="price .4 rows"):
            rows = forecast.backtest(
                changed,
                models,
                horizon=1,
                windows=12,
                step=1,
                **{role: ["price"]},
            )
        inside = rows[rows.ds.between("2026-03-30", "2026-04-02")]
        predictions.append(inside.prediction.to_numpy())
    assert len(predictions[0]) == 4
    np.testing.assert_array_equal(predictions[0], predictions[1])


def test_missing_hours_are_an_error():
    """StatsForecast 1391: a model counted rows, not hours, across a gap."""
    dates = pd.date_range("2026-01-01", periods=672, freq="h")
    waves = np.sin(2 * np.pi * np.arange(672) / 24)
    data = pd.DataFrame({"unique_id": "a", "ds": dates, "y": waves})
    models = {"daily": forecast.model("seasonal", period=24)}
    with pytest.raises(ValueError, match="not 2026-01-26 12:00:00"):
        forecast.predict(
            data.drop(index=range(600, 612)), models, horizon=24, freq="h"
        )
