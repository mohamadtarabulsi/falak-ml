# SPDX-License-Identifier: SUL-1.0
"""Check models of single series that learn from the latest periods only."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _local_distributions
from falak_ml.forecast import _local_recipes
from falak_ml.forecast import _predictor_presets
from falak_ml.forecast import _quantile_candidates
from falak_ml.forecast import smoothing
from falak_ml.forecast import theta

_MODELS = {
    "auto_ets": forecast.auto_ets,
    "auto_ets_samples": forecast.auto_ets_samples,
    "auto_theta": forecast.auto_theta,
    "theta_quantiles": forecast.theta_quantiles,
    "theta_samples": forecast.theta_samples,
}


def _sales(days=200, series=2):
    """Makes weekly patterns whose level moves up after the first half."""
    rng = np.random.default_rng(3)
    time = np.arange(days)
    level = np.where(time < days // 2, 20.0, 60.0)
    frames = [
        pd.DataFrame(
            {
                "unique_id": f"shop {number}",
                "ds": pd.date_range("2024-01-01", periods=days, freq="D"),
                "y": level
                + 5 * np.sin(time * 2 * np.pi / 7)
                + rng.normal(size=days),
            }
        )
        for number in range(series)
    ]
    return pd.concat(frames, ignore_index=True)


def _next(history, days=9):
    """Lists the dates that follow each series."""
    last = history["ds"].max()
    dates = pd.date_range(last, periods=days + 1, freq="D")[1:]
    keys = history["unique_id"].unique()
    return pd.MultiIndex.from_product(
        [keys, dates], names=["unique_id", "ds"]
    ).to_frame(index=False)


@pytest.mark.parametrize("name", _MODELS)
def test_older_rows_change_nothing(name):
    history = _sales()
    recent = history.groupby("unique_id").tail(60).reset_index(drop=True)
    limited = _MODELS[name](period=7, max_history=60)
    future = _next(history)
    actual = limited(history, future, freq="D")
    expected = _MODELS[name](period=7)(recent, future, freq="D")
    pd.testing.assert_frame_equal(actual, expected)
    everything = _MODELS[name](period=7)(history, future, freq="D")
    assert not np.allclose(actual["prediction"], everything["prediction"])
    # A limit above the length of the history reads every row.
    roomy = _MODELS[name](period=7, max_history=1_000)
    pd.testing.assert_frame_equal(roomy(history, future, freq="D"), everything)


@pytest.mark.parametrize("name", _MODELS)
@pytest.mark.parametrize("limit", [0, -5, 2.5, True, "60"])
def test_a_wrong_limit_stops_before_any_fit(name, limit):
    with pytest.raises(ValueError, match="max_history"):
        _MODELS[name](max_history=limit)


def test_theta_needs_four_rows():
    with pytest.raises(ValueError, match="at least 4"):
        forecast.auto_theta(max_history=3)


@pytest.mark.parametrize("name", _MODELS)
def test_saved_models_keep_the_limit(name):
    distribution = name not in ("auto_ets", "auto_theta")
    model = _MODELS[name](period=7, max_history=60)
    if distribution:
        saved = _local_distributions.encode(model)
        levels = saved["parameters"].get("quantiles") or ()
        restored, _ = _local_distributions.decode(saved, levels)
    else:
        saved = _local_recipes.encode(model)
        restored = _local_recipes.decode(saved)
    assert saved["parameters"]["max_history"] == 60
    history = _sales()
    pd.testing.assert_frame_equal(
        restored(history, _next(history), freq="D"),
        model(history, _next(history), freq="D"),
    )
    # Files of 0.6.0 don't have the setting, and their models read every row.
    del saved["parameters"]["max_history"]
    if distribution:
        old, _ = _local_distributions.decode(saved, levels)
    else:
        old = _local_recipes.decode(saved)
    pd.testing.assert_frame_equal(
        old(history, _next(history), freq="D"),
        _MODELS[name](period=7)(history, _next(history), freq="D"),
    )


@pytest.fixture(name="longest")
def _longest(monkeypatch):
    """Notes the longest history that each kind of model fits."""
    seen = {"ets": 0, "theta": 0}
    # pylint: disable-next=protected-access
    fit, estimate = smoothing._fit, theta._estimate

    def smooth(series, horizon, candidates, *args, **kwargs):
        seen["ets"] = max(seen["ets"], len(series))
        return fit(series, horizon, candidates, *args, **kwargs)

    def lines(values, *args):
        seen["theta"] = max(seen["theta"], len(values))
        return estimate(values, *args)

    monkeypatch.setattr(smoothing, "_fit", smooth)
    monkeypatch.setattr(theta, "_estimate", lines)
    return seen


@pytest.mark.parametrize("quantiles", [False, True])
def test_presets_limit_what_single_series_models_read(
    longest, monkeypatch, quantiles
):
    monkeypatch.setattr(_predictor_presets, "_LOCAL_ROWS", 50)
    plan = forecast.Predictor(2, freq="D")
    if quantiles:
        monkeypatch.setattr(
            _quantile_candidates.pretrained, "available", lambda: False
        )
        plan.fit_quantiles(_sales(), preset="best", windows=1)
    else:
        plan.fit(_sales(), preset="high_quality", windows=1)
    assert longest == {"ets": 50, "theta": 50}


def test_a_long_season_gets_three_cycles():
    assert _predictor_presets.local_rows(24) == 2_500
    assert _predictor_presets.local_rows(1_440) == 4_320
