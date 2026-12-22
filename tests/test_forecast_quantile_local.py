# SPDX-License-Identifier: SUL-1.0
"""Local benchmarks retain short and long histories across save and update."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _auto_quantiles_recipes as recipes


def _data():
    first = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=42),
            "y": np.arange(42) % 7,
            "unique_id": "first",
        }
    )
    second = first.iloc[10:].assign(unique_id="second", y=first.y * 10)
    return pd.concat([first, second], ignore_index=True)


def test_local_preset_keeps_all_rows_on_reload_and_update(tmp_path):
    """Local models can enter a managed search and refresh independently."""
    data = _data()
    train = data.loc[data.ds < data.ds.max() - pd.Timedelta(days=1)]
    result = forecast.Predictor(2).fit_quantiles(
        train, preset="local", windows=3
    )
    assert set(result.model_names) == {
        "naive",
        "seasonal_naive",
        "average",
        "seasonal_average",
        "npts",
        "kernel_npts",
        "quantile_ensemble",
    }
    path = tmp_path / "local.falak"
    result.save(path)
    restored = forecast.AutoQuantiles.load(path)
    pd.testing.assert_frame_equal(restored.leaderboard, result.leaderboard)
    refreshed = result.refresh(data)
    advanced = restored.advance(data)
    pd.testing.assert_frame_equal(
        advanced.predict_quantiles(models=advanced.model_names),
        refreshed.predict_quantiles(models=refreshed.model_names),
    )
    pd.testing.assert_frame_equal(advanced.leaderboard, refreshed.leaderboard)


@pytest.mark.parametrize(
    "model",
    [
        forecast.baseline_quantiles("average"),
        forecast.baseline_quantiles("seasonal_naive", period=3),
        forecast.npts_quantiles(window=15, decay=0.01),
        forecast.kernel_npts_quantiles(period=4, kernel="gaussian"),
    ],
)
def test_per_series_results_with_release_delay(model):
    """Each history uses all observations released before its origin."""
    data = _data()
    data["available_at"] = data.ds + pd.Timedelta(days=2)
    full = forecast.probabilistic(data, {"local": model}, horizon=2)
    for key, rows in data.groupby("unique_id"):
        one = forecast.probabilistic(rows, {"local": model}, horizon=2)
        pd.testing.assert_frame_equal(
            full.loc[full.unique_id == key].reset_index(drop=True), one
        )


def test_custom_archive_recovers_distribution_options(tmp_path):
    """Custom phase, decay, kernel and sampled path settings survive load."""
    levels = (0.9, 0.1, 0.5)
    models = {
        "season": forecast.baseline_quantiles(
            "seasonal_average", period=3, quantiles=levels
        ),
        "kernel": forecast.kernel_npts_quantiles(
            quantiles=levels, weights=0.2, kernel="gaussian"
        ),
        "analytic": forecast.npts_quantiles(
            period=3, decay=0.08, window=9, quantiles=levels
        ),
        "sampled": forecast.kernel_npts_samples(
            kernel="gaussian", weights=0.5, num_samples=10, seed=17
        ),
        "simulated": forecast.npts_samples(
            num_samples=10, seed=99, quantiles=levels
        ),
    }
    data = _data()
    result = forecast.auto_quantiles(
        data, models, horizon=2, windows=2, quantiles=tuple(sorted(levels))
    )
    path = tmp_path / "custom.falak"
    result.save(path)
    loaded = forecast.AutoQuantiles.load(path)
    pd.testing.assert_frame_equal(
        loaded.predict_quantiles(data, models=tuple(models)),
        result.predict_quantiles(models=tuple(models)),
    )


def test_local_archives_reject_custom_callables_and_extra_paths():
    """An archive can describe only built-in distribution recipes."""
    custom = forecast.kernel_npts_quantiles(calendar=lambda dates: dates)
    with pytest.raises(ValueError, match="built-in"):
        recipes.encode(custom)
    spec = recipes.encode(forecast.npts_samples())
    spec["parameters"]["num_samples"] = 100_001
    with pytest.raises(ValueError, match="Too many sample"):
        recipes.decode(spec, (0.5,))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("name", "unregistered", "Unknown local distribution"),
        ("parameters", {}, "Invalid local distribution parameters"),
        ("extra", {}, "Invalid local distribution fields"),
    ],
)
def test_closed_recipe_schema(field, value, message):
    """Unknown fields and unregistered factories are refused."""
    spec = recipes.encode(forecast.npts_samples())
    spec[field] = value
    with pytest.raises(ValueError, match=message):
        recipes.decode(spec, (0.5,))


def test_invalid_marginal_levels_are_rejected():
    """A saved recipe has to support the original selection probabilities."""
    spec = recipes.encode(forecast.npts_quantiles())
    with pytest.raises(ValueError, match="Invalid saved quantile levels"):
        recipes.decode(spec, (0.123,))
    spec["parameters"]["quantiles"] = None
    with pytest.raises(ValueError, match="Missing local quantile levels"):
        recipes.decode(spec, (0.5,))


def test_noncanonical_seasonal_recipe_rejected():
    """A serialized baseline must specify its effective cycle length."""
    spec = recipes.encode(forecast.baseline_quantiles("seasonal_naive"))
    spec["parameters"]["period"] = None
    with pytest.raises(ValueError, match="Noncanonical"):
        recipes.decode(spec, (0.5,))
