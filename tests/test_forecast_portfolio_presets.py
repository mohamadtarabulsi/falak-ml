# SPDX-License-Identifier: SUL-1.0
"""Preset coverage, temporal boundaries and portable tuned predictors."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _history(count=38):
    day = np.arange(count)
    return pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=count),
            "y": 30 + day / 10 + np.sin(day),
        }
    )


def test_medium_quality_promotion_and_roundtrip(tmp_path):
    """Every family has a baseline before pooled models receive variants."""
    template = forecast.Predictor(2, metric="mae", direction=True)
    result = forecast.tune_portfolio(
        _history(),
        template,
        preset="medium_quality",
        trials=12,
        windows=1,
        ensemble_windows=1,
        calibration_windows=1,
        variants_per_family=2,
    )
    names = (
        "naive",
        "seasonal",
        "ets",
        "theta",
        "ridge",
        "extra_trees",
        "hist_boosting",
        "direct_ridge",
    )
    assert result.family_order == names
    assert len(result.winners) == 12
    assert "miss_rate" in result.validation
    assert result.failures.empty
    for index, family in enumerate(names, start=1):
        assert result.parameters[f"trial-{index}"] == {
            "family": family,
            "variant": "default",
        }
    for index, family in enumerate(names[-4:], start=9):
        trial = result.parameters[f"trial-{index}"]
        assert trial["family"] == family
        assert trial["variant"] == "tuned"
        assert trial["strategy"] == (
            "direct" if family == "direct_ridge" else "recursive"
        )
    destination = tmp_path / "quality.falak"
    result.save(destination)
    restored = forecast.PortfolioResult.load(destination)
    assert restored.best_params == result.best_params
    pd.testing.assert_frame_equal(result.validation, restored.validation)
    pd.testing.assert_frame_equal(
        result.predictor.predict(), restored.predictor.refit_full().predict()
    )


def test_later_labels_do_not_affect_selection():
    """The same search runs even if the last two blocks are corrupted."""

    def run(frame):
        return forecast.tune_portfolio(
            frame,
            forecast.Predictor(2, past=("volume",)),
            preset="fast",
            windows=2,
            ensemble_windows=1,
            calibration_windows=1,
            trials=6,
            seed=32,
        )

    data = _history().assign(volume=1.0)
    original = run(data)
    assert original.parameters["trial-4"]["strategy"] == "stacked"
    data.loc[data.index[-4:], "y"] += 100
    changed = run(data)
    assert original.winners == changed.winners
    assert original.parameters == changed.parameters
    pd.testing.assert_frame_equal(original.validation, changed.validation)
    assert not original.predictor.leaderboard().equals(
        changed.predictor.leaderboard()
    )


def test_long_delay_during_blend_limits_search_lookback():
    """A release backlog in a later block can require a longer lead."""
    data = _history(25)
    data["available_at"] = data.ds
    data.loc[13:21, "available_at"] = data.ds.iloc[22]
    result = forecast.tune_portfolio(
        data,
        forecast.Predictor(3),
        windows=1,
        ensemble_windows=4,
        preset="medium_quality",
        trials=2,
        exclude=(
            "naive",
            "seasonal",
            "ets",
            "theta",
            "ridge",
            "extra_trees",
            "hist_boosting",
        ),
    )
    assert result.family_order == ("direct_ridge",)
    assert result.parameters["trial-2"]["lags"] == "1"
    assert result.parameters["trial-2"]["window"] == 0
    assert len(result.predictor.predict()) == 3


def test_best_quality_tunes_direct_variants_with_weights():
    result = forecast.tune_portfolio(
        _history().assign(weight=1.0),
        forecast.Predictor(2, sample_weight="weight"),
        preset="best_quality",
        trials=4,
        windows=3,
        ensemble_windows=1,
        exclude=("ridge", "hist_boosting", "extra_trees"),
    )
    assert result.family_order == ("direct_ridge", "direct_hist_boosting")
    trial = result.parameters["trial-4"]
    assert trial["strategy"] == "direct"
    assert trial["model"] == "hist_boosting"


def test_comprehensive_reuses_gradient_boosting_search():
    result = forecast.tune_portfolio(
        _history(),
        forecast.Predictor(1),
        preset="comprehensive",
        exclude=(
            "naive",
            "seasonal",
            "auto_theta",
            "ridge",
            "hist_boosting",
            "extra_trees",
            "random_forest",
        ),
        trials=2,
        windows=1,
        ensemble_windows=1,
    )
    assert result.family_order == ("boosting",)
    trial = result.parameters["trial-2"]
    assert trial["model"] == "gradient_boosting"
    assert "gradient_boosting.learning_rate" in trial


def test_static_members_run_once():
    result = forecast.tune_portfolio(
        _history(),
        forecast.Predictor(2),
        preset="fast",
        exclude=("ridge",),
        trials=10,
        windows=1,
        ensemble_windows=1,
    )
    assert result.family_order == ("naive", "seasonal")
    assert len(result.parameters) == 2


def test_deadline_still_produces_deployable_forecast():
    result = forecast.tune_portfolio(
        _history(),
        forecast.Predictor(2),
        preset="high_quality",
        trials=10,
        time_limit=1e-20,
    )
    assert result.search.stopped_by == "time_limit"
    assert result.search.completed == 1
    assert result.winners == {"naive": "trial-1"}
    assert len(result.predictor.predict()) == 2


@pytest.mark.parametrize(
    "options,message",
    [
        ({"preset": "fast", "families": {}}, "families or preset"),
        ({"preset": "fast", "trials": 2}, "one trial per model family"),
        ({"preset": "fast", "exclude": ["gru"]}, "Unknown models"),
        (
            {"preset": "fast", "exclude": ["ridge", "naive", "seasonal"]},
            "removed every",
        ),
        ({"exclude": ["seasonal"]}, "requires a preset"),
        ({"exclude": ""}, "requires a preset"),
        ({"preset": "unknown"}, "Expected preset"),
        ({"windows": "invalid"}, "windows must"),
        ({"windows": False}, "windows must"),
    ],
)
def test_invalid_preset_configuration(options, message):
    with pytest.raises(ValueError, match=message):
        forecast.tune_portfolio(_history(), forecast.Predictor(2), **options)


@pytest.mark.parametrize("delay,count", [(0, 2), (1, 1)])
def test_automatic_selection_reserves_blend_and_calibration(delay, count):
    """Both stages leave room for data still unpublished at the boundary."""
    history = _history(18)
    if delay:
        history["available_at"] = history["ds"] + pd.Timedelta(days=delay)
        # The final label is already known at the deployment origin.
        history.loc[17, "available_at"] = history.loc[17, "ds"]

    def run(windows):
        return forecast.tune_portfolio(
            history,
            forecast.Predictor(2, metric="mae"),
            preset="fast",
            exclude=("naive", "ridge"),
            windows=windows,
            ensemble_windows=2,
            calibration_windows=1,
        )

    result = run("auto")
    assert result.family_order == ("seasonal",)
    assert result.validation["n"].tolist() == [2 * count]
    pd.testing.assert_frame_equal(result.validation, run(count).validation)
    blend = result.predictor.validation_predictions()
    calibration = result.predictor.calibration_predictions()
    dates = history["ds"]
    assert set(blend["origin"]) == set(dates.iloc[12 - delay : 16 - delay : 2])
    assert set(calibration["origin"]) == {dates.iloc[16]}
    expected = history["y"].iloc[11:13]
    np.testing.assert_allclose(
        result.predictor.predict()["prediction"], expected
    )


@pytest.mark.parametrize("windows,targets", [(None, 10), (2, 4)])
def test_best_quality_defaults_to_automatic_selection(windows, targets):
    result = forecast.tune_portfolio(
        _history(),
        forecast.Predictor(2),
        preset="best_quality",
        exclude=(
            "auto_ets",
            "dynamic_theta",
            "ridge",
            "extra_trees",
            "hist_boosting",
            "direct_ridge",
            "direct_hist_boosting",
        ),
        windows=windows,
    )
    assert result.family_order == ("naive", "seasonal")
    assert result.validation["n"].tolist() == [targets, targets]


def test_search_families_support_automatic_windows():
    result = forecast.tune_portfolio(
        _history(80),
        forecast.Predictor(2),
        families=forecast.auto_search("ridge", differences=False),
        windows="auto",
        trials=1,
    )
    assert result.validation["n"].tolist() == [10]
