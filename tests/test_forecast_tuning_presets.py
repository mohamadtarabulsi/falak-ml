# SPDX-License-Identifier: SUL-1.0
"""Single-winner selection across Predictor quality presets."""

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


def test_best_quality_uses_predictor_windows_and_refit_defaults():
    """Check automatic scheduling against explicit five-fold validation."""
    data = _history().assign(weight=1.0)
    template = forecast.Predictor(2, sample_weight="weight")
    options = dict(
        preset="best_quality",
        exclude=("extra_trees", "hist_boosting", "direct_hist_boosting"),
        trials=4,
    )
    result = forecast.tune_predictor(data, template, **options)
    manual = forecast.tune_predictor(
        data, template, windows=5, validation_refit=2, **options
    )
    assert result.validation["n"].tolist() == [10] * 4
    pd.testing.assert_frame_equal(result.validation, manual.validation)
    assert list(result.parameters.values())[:2] == [
        {"family": "ridge", "variant": "default"},
        {"family": "direct_ridge", "variant": "default"},
    ]
    assert result.parameters["trial-3"]["strategy"] == "recursive"
    assert result.parameters["trial-4"]["strategy"] == "direct"


def test_validation_suffix_and_calibration_roundtrip(tmp_path):
    """Equivalent validation splits keep calibration out of selection."""
    data = _history().assign(volume=5.0)
    template = forecast.Predictor(
        2, metric="mae", direction=True, past=("volume",)
    )
    options = dict(
        preset="fast",
        calibration_windows=3,
        seed=7,
        trials=4,
    )
    first = forecast.tune_predictor(
        data.iloc[:26], template, tuning_data=data.iloc[26:], **options
    )
    assert first.parameters["trial-4"]["strategy"] == "stacked"
    assert first.validation["n"].tolist() == [6] * 4
    assert "miss_rate" in first.validation
    data.loc[32:, "y"] += 1000
    second = forecast.tune_predictor(
        data,
        template,
        cutoffs=pd.DatetimeIndex(data.ds.iloc[26:32:2]),
        **options,
    )
    assert first.parameters == second.parameters
    pd.testing.assert_frame_equal(first.validation, second.validation)
    assert not first.predictor.predict().equals(second.predictor.predict())

    path = tmp_path / "winner.falak"
    first.save(path)
    restored = forecast.PredictorTuningResult.load(path)
    assert first.best_params == restored.best_params
    pd.testing.assert_frame_equal(first.validation, restored.validation)
    pd.testing.assert_frame_equal(
        first.predictor.predict_quantiles(quantiles=(0.25, 0.75)),
        restored.predictor.predict_quantiles(quantiles=(0.25, 0.75)),
    )


def test_fixed_recipes_only_run_once():
    """Removing the sole tunable recipe cannot repeat the same baseline."""
    result = forecast.tune_predictor(
        _history(7),
        forecast.Predictor(2),
        preset="fast",
        exclude=("ridge",),
        trials=8,
        windows=1,
    )
    assert result.parameters == {
        "trial-1": {"family": "naive", "variant": "default"}
    }


def test_one_budget_spans_all_preset_families():
    result = forecast.tune_predictor(
        _history(),
        forecast.Predictor(2),
        preset="fast",
        time_limit=1e-12,
        trials=6,
    )
    assert result.search.stopped_by == "time_limit"
    assert result.best_params == {"family": "naive", "variant": "default"}
    assert len(result.predictor.predict()) == 2


@pytest.mark.parametrize(
    "options,message",
    [
        (
            {"preset": "fast", "suggest": forecast.auto_search()},
            "either suggest",
        ),
        ({"exclude": ("naive",)}, "requires a preset"),
        ({"preset": "fast", "exclude": ("ets",)}, "Unknown models"),
        ({"preset": "fast", "trials": 1}, "one trial per model family"),
        ({"preset": "fast", "on_trial": print}, "Optuna-backed suggest"),
        ({"windows": (2, 3)}, "Staged windows"),
        ({"preset": "fast", "validation_refit": "daily"}, "validation_refit"),
    ],
)
def test_invalid_combinations(options, message):
    with pytest.raises(ValueError, match=message):
        forecast.tune_predictor(_history(), forecast.Predictor(2), **options)
