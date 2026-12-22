# SPDX-License-Identifier: SUL-1.0
"""Tests the ordered tabular search, deployment and validation cutoffs."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("sklearn")


def _panel():
    """Makes a staggered panel with two IDs and planned and observed inputs."""
    dates = pd.date_range("2025-01-01", periods=47)
    index = np.arange(len(dates))
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates,
                    "y": (index % 3 + 2) * (i + 2) + np.sin(index / 3),
                    "category": name + "-region",
                    "area": i + 2,
                    "traffic": (index * 17) % 7,
                    "campaign": index % 3,
                    "known_at": dates - pd.Timedelta(days=7),
                    "weight": (index % 4).astype(float),
                }
            ).iloc[4 * i :]
            for i, name in enumerate(("first", "second"))
        ],
        ignore_index=True,
    )


def test_portable_search_round_trip(tmp_path):
    """All six families and three strategies support archives and refits."""
    data = _panel()[["unique_id", "ds", "y"]]
    actual = data.groupby("unique_id").tail(2)
    result = forecast.auto_tabular(
        data.drop(index=actual.index), horizon=2, windows=1, metric="mae"
    )
    assert len(result.model_names) == 19
    assert set(result.evaluate(actual).model) == set(result.model_names)
    path = tmp_path / "portable.fv"
    result.save(path)
    loaded = forecast.Predictor.load(path)
    for name in result.model_names:
        np.testing.assert_allclose(
            loaded.predict(model=name).prediction,
            result.predict(model=name).prediction,
            rtol=1e-12,
            atol=1e-12,
        )
    np.testing.assert_allclose(
        loaded.update(actual, refit=True).predict().prediction,
        result.update(actual, refit=True).predict().prediction,
    )


def test_features_blend_and_calibration():
    """Uses observed inputs, one-hot series attributes and per-lead plans."""
    panel = _panel()
    actual = panel.groupby("unique_id").tail(2)
    train = panel.drop(index=actual.index)
    options = dict(
        horizon=2,
        families=("ridge", "elastic_net"),
        known=["campaign"],
        static=["area"],
        categorical=["category"],
        past=["traffic"],
        known_by_horizon={2: ()},
        sample_weight="weight",
        horizon_weight=(1.0, 2.0),
        regression_options={"lags": (1, 3), "windows": (4,)},
        windows=2,
        calibration_windows=2,
        time_limit=120,
    )
    result = forecast.auto_tabular(train, **options)
    assert result.search_report.completed == 4
    assert len(result.calibration_predictions()) == 2 * 2 * 2 * 5
    assert not any("recursive" in name for name in result.model_names)
    future = actual[["unique_id", "ds", "campaign", "known_at"]]
    before = result.predict(future)
    changed = future.copy()
    mask = changed.ds == actual.ds.max()
    changed.loc[mask, "campaign"] += 999
    pd.testing.assert_frame_equal(before, result.predict(changed))
    with pytest.raises(ValueError):
        result.predict(future.assign(known_at=actual.ds))
    # Calibration outcomes must never alter model choice.
    altered = train.copy()
    altered.loc[altered.ds > train.ds.max() - pd.Timedelta(days=4), "y"] += 50
    again = forecast.auto_tabular(altered, **options)
    pd.testing.assert_frame_equal(
        result.validation_predictions(), again.validation_predictions()
    )
    assert result.weights == again.weights
    assert not result.calibration_predictions().equals(
        again.calibration_predictions()
    )


def test_seeded_rounds_keep_family_settings_across_subsets():
    """Family-specific draws are stable when changing the search order."""
    all_models = forecast.tabular_models(2, rounds=3, seed=88)
    assert len(all_models) == (3 * 6 - 1) * 3
    assert "linear_stacked_3" not in all_models
    assert not all_models["linear_stacked_2"].estimator[1].fit_intercept
    assert all_models["linear_stacked"].estimator[1].fit_intercept
    options = dict(families=["extra_trees"], rounds=2)
    subset = forecast.tabular_models(1, seed=np.int64(88), **options)
    assert tuple(subset) == ("extra_trees_direct", "extra_trees_direct_2")
    expected = all_models["extra_trees_stacked_2"].estimator.get_params()
    assert subset["extra_trees_direct_2"].estimator.get_params() == expected
    other = forecast.tabular_models(1, seed=89, **options)
    assert other["extra_trees_direct_2"].estimator.get_params() != expected


def test_expanded_combines_builtin_and_discovered_families(tmp_path):
    """Exercises boosting on real weighted panel data."""
    models = forecast.tabular_models(1, preset="expanded")
    for name in ("lightgbm", "catboost", "xgboost"):
        found = importlib.util.find_spec(name) is not None
        assert (f"{name}_direct" in models) == found
    result = forecast.auto_tabular(
        _panel(),
        horizon=1,
        windows=1,
        sample_weight="weight",
        families=("gradient_boosting", "hist_gradient_boosting"),
        rounds=2,
    )
    assert len(result.model_names) == 5
    assert np.isfinite(result.predict().prediction).all()
    path = tmp_path / "expanded.fv"
    result.save(path)
    loaded = forecast.Predictor.load(path)
    refit = loaded.refit_full()
    for name in result.model_names:
        expected = result.predict(model=name).prediction
        for candidate in (loaded, refit):
            np.testing.assert_allclose(
                candidate.predict(model=name).prediction, expected, rtol=1e-12
            )


@pytest.mark.parametrize("name", ["lightgbm", "xgboost", "catboost"])
def test_optional_boosters(name):
    """Fits the real estimator with and without weights and a flat series."""
    if importlib.util.find_spec(name) is None:
        with pytest.raises(ImportError, match=name):
            forecast.tabular_models(1, families=[name])
        return
    data = _panel()
    options = dict(horizon=1, families=[name], windows=1)
    plain = forecast.auto_tabular(data, **options)
    weighted = forecast.auto_tabular(data, sample_weight="weight", **options)
    assert np.isfinite(plain.predict().prediction).all()
    assert np.isfinite(weighted.predict().prediction).all()
    assert not np.allclose(
        plain.predict().prediction, weighted.predict().prediction
    )
    flat = forecast.auto_tabular(
        data.assign(y=5.0), sample_weight="weight", **options
    )
    np.testing.assert_allclose(flat.predict().prediction, 5.0)


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"preset": "unknown"}, ValueError, "preset"),
        ({"families": "ridge"}, TypeError, "families"),
        ({"families": ["svm"]}, ValueError, "families"),
        ({"families": ["ridge", "ridge"]}, ValueError, "families"),
        ({"strategies": []}, ValueError, "strategies"),
        ({"rounds": 0}, ValueError, "rounds"),
        ({"seed": True}, ValueError, "seed"),
        ({"seed": 2**32}, ValueError, "seed"),
        ({"strategy": "recursive"}, ValueError, "strategies"),
        ({"known_by_horizon": ["feature"]}, TypeError, "known_by_horizon"),
        (
            {"past": ("sales",), "strategies": ("recursive",)},
            ValueError,
            "strategies",
        ),
        (
            {"known_by_horizon": {1: ["sales"]}, "strategies": ["recursive"]},
            ValueError,
            "strategies",
        ),
    ],
)
def test_invalid_choices(options, error, message):
    """Rejects invalid or incompatible candidates before model fitting."""
    with pytest.raises(error, match=message):
        forecast.tabular_models(2, **options)


def test_invalid_regression_options():
    """Keeps regression settings separate from the predictor's arguments."""
    with pytest.raises(TypeError, match="regression_options"):
        forecast.auto_tabular(_panel(), horizon=1, regression_options=[])
