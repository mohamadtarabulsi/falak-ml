# SPDX-License-Identifier: SUL-1.0
"""Stacked forecasts of a frozen regression against one date at a time."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast import _frozen_windows
from falak_ml.forecast import runner


class _Counted(linear_model.Ridge):
    """Counts how often any fitted copy predicts."""

    calls = 0

    def predict(self, X):
        type(self).calls += 1
        return super().predict(X)


def _panel(seed, *, count=70, delays=(0,), starts=(0, 0, 0)):
    """Draws a panel with late labels, inputs and different start dates."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=count)
    parts = []
    for index, start in enumerate(starts):
        late = pd.to_timedelta(rng.choice(delays, size=count), unit="D")
        price = rng.normal(size=count)
        part = pd.DataFrame(
            {
                "unique_id": f"s{index}",
                "ds": dates,
                "available_at": dates + late,
                "price": price,
                "known_at": dates - pd.Timedelta(days=9),
                "visits": rng.uniform(size=count),
                "area": 1.0 + index,
                "kind": ["shop", "web"][index % 2],
                "y": 20 * index + price + np.sin(np.arange(count) / 2),
            }
        )
        parts.append(part.iloc[start:])
    return pd.concat(parts, ignore_index=True)


def _both(monkeypatch, data, models, **options):
    """Runs the stacked path and the ordinary path on the same request."""
    stacked = forecast.regression_backtest(data, models, **options)
    with monkeypatch.context() as patch:
        patch.setattr(
            _frozen_windows, "forecast_windows", runner.forecast_windows
        )
        expected = forecast.regression_backtest(data, models, **options)
    return stacked, expected


def _same(first, second):
    """Allows only the last digits of a matrix product to differ."""
    pd.testing.assert_frame_equal(first, second, rtol=1e-11, atol=1e-11)


def _models(strategy):
    recipe = dict(strategy=strategy, lags=(1, 3), windows=(4,), ewm=(0.4,))
    return {
        "scaled": forecast.regression(**recipe),
        "raw": forecast.regression(_Counted(), scale=False, **recipe),
    }


@pytest.mark.parametrize("refit", [False, 1, 4])
@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
@pytest.mark.parametrize("delays", [(0,), (0, 1, 3)])
def test_stacked_dates_match_one_date_at_a_time(
    monkeypatch, delays, strategy, refit
):
    data = _panel(8, delays=delays, starts=(0, 11, 4))
    if strategy != "recursive" and len(delays) > 1:
        # A direct model covers the longest delay only if it starts there.
        late = data["ds"] >= "2024-02-19"
        data.loc[late, "available_at"] = data["ds"] + pd.Timedelta(days=1)
    run, expected = _both(
        monkeypatch,
        data,
        _models(strategy),
        horizon=3,
        windows=15,
        step=1,
        known=["price"],
        static=["area"],
        categorical=["kind"],
        refit=refit,
    )
    _same(run.predictions, expected.predictions)
    _same(run.fitted, expected.fitted)


def test_past_inputs_follow_each_date(monkeypatch):
    data = _panel(3, delays=(2,))
    run, expected = _both(
        monkeypatch,
        data,
        _models("direct"),
        horizon=2,
        windows=12,
        step=2,
        past=["visits"],
        refit=False,
    )
    _same(run.predictions, expected.predictions)


def test_a_frozen_model_predicts_once_per_lead():
    _Counted.calls = 0
    data = _panel(5)
    forecast.regression_backtest(
        data,
        {"m": forecast.regression(_Counted(), lags=(1,))},
        horizon=2,
        windows=30,
        step=1,
        fitted=False,
        refit=False,
    )
    # The first date is forecast alone after the fit.
    assert _Counted.calls == 4


def test_small_stacks_give_the_same_rows(monkeypatch):
    options = dict(horizon=3, windows=20, step=1, refit=False)
    data = _panel(6, delays=(0, 2))
    whole = forecast.regression_backtest(data, _models("recursive"), **options)
    monkeypatch.setattr(_frozen_windows, "_LIMIT", 200)
    parts = forecast.regression_backtest(data, _models("recursive"), **options)
    _same(whole.predictions, parts.predictions)


def test_later_labels_do_not_change_earlier_forecasts():
    data = _panel(9, delays=(1, 2))
    options = dict(horizon=1, windows=25, step=1, refit=False, level=None)
    before = forecast.regression_backtest(data, _models("recursive"), **options)
    cutoff = pd.Timestamp("2024-02-25")
    changed = data.copy()
    changed.loc[changed["available_at"] >= cutoff, "y"] += 500
    after = forecast.regression_backtest(
        changed, _models("recursive"), **options
    )
    early = before.predictions["origin"] <= cutoff
    assert early.sum() > 60 and (~early).sum() > 30
    first, second = before.predictions, after.predictions
    np.testing.assert_array_equal(
        first.loc[early, "prediction"], second.loc[early, "prediction"]
    )
    assert (first["prediction"] != second["prediction"])[~early].any()


def test_errors_name_the_first_bad_date():
    data = _panel(4)
    late = data["ds"] == "2024-03-01"
    data.loc[late, "known_at"] = pd.Timestamp("2024-02-29")
    options = dict(horizon=2, windows=20, step=1, known=["price"], refit=False)
    with pytest.raises(ValueError, match="known_at must be strictly before"):
        forecast.regression_backtest(data, _models("recursive"), **options)
    data = _panel(4)
    late = data["ds"] >= "2024-03-01"
    data.loc[late, "available_at"] = data["ds"] + pd.Timedelta(days=3)
    with pytest.raises(ValueError, match="exceeds fitted direct") as caught:
        forecast.regression_backtest(
            data, _models("direct"), horizon=2, windows=20, step=1, refit=False
        )
    assert "2024-03-02" in str(caught.value.__notes__)
