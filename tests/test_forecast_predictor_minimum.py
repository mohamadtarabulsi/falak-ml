# SPDX-License-Identifier: SUL-1.0
"""Checks candidate-dependent history requirements at validation origins."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _data(size=20):
    dates = pd.date_range("2025-01-01", periods=size)
    return pd.DataFrame(
        {
            "unique_id": "item",
            "ds": dates,
            "y": np.arange(size, dtype=float),
            "available_at": dates,
        }
    )


def _ridge(lag=13, strategy="direct"):
    return forecast.regression(
        lags=(lag,), windows=(), ewm=(), strategy=strategy
    )


@pytest.mark.parametrize(
    ("candidate", "first"),
    [
        (_ridge(), 16),
        (_ridge(strategy="stacked"), 16),
        (_ridge(strategy="recursive"), 14),
        (forecast.seasonal(15), 16),
        (forecast.model("holt_winters", period=8), 16),
        (forecast.model("moving_average", window=15), 16),
        (forecast.model("ets", period=8, code="AAA"), 16),
    ],
)
def test_auto_matches_explicit_feasible_suffix(candidate, first):
    """Retain all consecutive feasible dates for a specified recipe."""
    data = _data()
    choices = {"test": candidate}
    auto = forecast.Predictor(2).fit(data, choices, windows="auto")
    manual = forecast.Predictor(2).fit(
        data, choices, cutoffs=pd.DatetimeIndex(data.ds[first::2])
    )
    pd.testing.assert_frame_equal(
        auto.validation_predictions(), manual.validation_predictions()
    )


def test_publication_bridge_requires_extra_direct_leads():
    """Both missing history and longer leads reduce feasible windows."""
    data = _data()
    data.loc[15, "available_at"] = data.ds[16]
    data.loc[17, "available_at"] = data.ds[18]
    fit = forecast.Predictor(2).fit(data, {"test": _ridge()}, windows="auto")
    evidence = fit.validation_predictions()
    assert set(evidence.origin) == {data.ds[18]}
    assert evidence.bridge.eq(1).all()


def test_auto_respects_positive_weight_requirement():
    """Rows in the lag context cannot stand in for weighted targets."""
    data = _data()
    data["weight"] = np.where(data.index < 16, 0.0, 1.0)
    fit = forecast.Predictor(2, sample_weight="weight").fit(
        data, {"test": _ridge(3)}, windows="auto"
    )
    assert set(fit.validation_predictions().origin) == {data.ds[18]}


def test_infeasible_automatic_and_explicit_windows():
    """Report the blocking member and preserve explicit dates."""
    data = _data()
    choices = {"test": _ridge(17)}
    with pytest.raises(ValueError, match="test.*lead 2.*lookback 17"):
        forecast.Predictor(2).fit(data, choices, windows="auto")
    with pytest.raises(ValueError, match="yearly.*21 released"):
        forecast.Predictor(2).fit(
            data, {"yearly": forecast.seasonal(21)}, windows="auto"
        )
    with pytest.raises(ValueError):
        forecast.Predictor(2).fit(data, {"test": _ridge()}, windows=5)


def test_known_release_limits_historical_training():
    """Known inputs become usable only for the latest historical targets."""
    data = _data()
    data["promo"] = 3.0
    data["known_at"] = [
        date if index < 16 else date - pd.Timedelta(3, "D")
        for index, date in enumerate(data.ds)
    ]
    fit = forecast.Predictor(2, known=("promo",)).fit(
        data, {"test": _ridge(3)}, windows="auto"
    )
    assert set(fit.validation_predictions().origin) == {data.ds[18]}


def test_automatic_validation_excludes_calibration_suffix():
    """A longer final fit does not imply permission to use calibration rows."""
    data = _data(24)
    fit = forecast.Predictor(2).fit(
        data, {"test": _ridge()}, windows="auto", calibration_windows=2
    )
    assert set(fit.validation_predictions().origin) == set(data.ds[16:20:2])
    assert set(fit.calibration_predictions().origin) == set(data.ds[20::2])


def test_auto_planning_respects_exclusions_and_skip():
    """Dropped or isolated members must not shrink the healthy model's grid."""
    data = _data()
    choices = {"yearly": forecast.seasonal(21), "baseline": _ridge(3)}
    for options in ({"exclude": ("yearly",)}, {"on_error": "skip"}):
        fit = forecast.Predictor(2).fit(
            data, choices, windows="auto", **options
        )
        assert set(fit.validation_predictions().origin) == set(data.ds[10::2])


@pytest.mark.parametrize("on_error", ["raise", "skip"])
def test_auto_keeps_seasonal_baseline_when_it_is_the_only_choice(on_error):
    """A week of history is available only at the last two origins."""
    data = _data(12)
    options = dict(preset="fast", exclude=("naive", "ridge"))
    preview = forecast.Predictor(2).candidates(data, windows="auto", **options)
    assert set(preview) == {"seasonal"}
    auto = forecast.Predictor(2).fit(
        data, windows="auto", on_error=on_error, **options
    )
    manual = forecast.Predictor(2).fit(data, windows=2, **options)
    pd.testing.assert_frame_equal(
        auto.validation_predictions(), manual.validation_predictions()
    )


def test_best_quality_tuning_recovers_conditional_family():
    """Single-winner tuning should use the same feasible origins as fit."""
    data = _data(12)
    result = forecast.tune_predictor(
        data,
        forecast.Predictor(2),
        preset="best_quality",
        trials=3,
        exclude=(
            "naive",
            "auto_ets",
            "dynamic_theta",
            "ridge",
            "extra_trees",
            "hist_boosting",
            "direct_ridge",
            "direct_hist_boosting",
        ),
    )
    assert result.best_params["family"] == "seasonal"
    assert set(result.predictor.validation_predictions().origin) == set(
        data.ds[8::2]
    )


def test_auto_checks_released_history_for_weighted_stacked_preset():
    """The first origin has no target beyond the reporting gap and horizon."""
    data = _data(12)
    data.loc[3:5, "available_at"] += pd.Timedelta(2, "D")
    data["weight"] = 1.0
    data["signal"] = data["y"] / 10
    predictor = forecast.Predictor(2, past=("signal",), sample_weight="weight")
    with pytest.raises(ValueError, match="Insufficient released history"):
        predictor.fit(data, preset="fast", windows=3)
    predictor.fit(data, preset="fast", windows="auto")
    assert set(predictor.validation_predictions().origin) == set(data.ds[8::2])


def test_auto_reports_impossible_exclusions():
    """A full seasonal week cannot fit even at the last eligible origin."""
    with pytest.raises(ValueError, match="exclude removed every"):
        forecast.Predictor(2).fit(
            _data(8), preset="fast", exclude=("naive", "ridge"), windows="auto"
        )
    with pytest.raises(ValueError, match="exclude removed every"):
        forecast.Predictor(2).fit(
            _data(12), {"test": _ridge(1)}, exclude=("test",), windows="auto"
        )
