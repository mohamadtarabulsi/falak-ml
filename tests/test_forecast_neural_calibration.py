# SPDX-License-Identifier: SUL-1.0
"""Tests marginal calibration on held-out dates with publication delays."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _neural_sampling


def _panel():
    """Uses a two-day publication delay and one planned event."""
    data = pd.DataFrame(
        {
            "unique_id": np.repeat(["b", "a"], 34),
            "ds": list(pd.date_range("2026-01-01", periods=34)) * 2,
            "y": np.r_[np.arange(34) % 5, 100 + np.arange(34) % 10].astype(
                float
            ),
            "known_at": pd.Timestamp("2025-12-01"),
        }
    )
    data["event"] = (data.ds.dt.day % 7 == 2).astype(int)
    data["available_at"] = data.ds + pd.Timedelta(2, unit="D")
    return data


def _recipe(family="negative_binomial"):
    return forecast.neural(
        "deepar",
        likelihood=family,
        epochs=2,
        hidden_size=8,
        context=6,
        block_size=3,
        calendar=False,
        validation_windows=1,
    )


def _evaluate(data, model, *, windows=3, levels=None):
    """Evaluates one issue date after reserving three two-day blocks."""
    sampler = forecast.neural_samples(
        model,
        calibration_windows=windows,
        seed=77,
        num_samples=41,
        quantiles=levels,
    )
    return forecast.probabilistic(
        data, {"net": sampler}, horizon=2, windows=1, known=["event"]
    )


@pytest.mark.parametrize(
    "family", ["gaussian", "negative_binomial", "student_t", "quantile"]
)
def test_delayed_calibration_matches_training_prefix(tmp_path, family):
    """Compares against a network frozen before the first calibration origin."""
    pytest.importorskip("torch")
    data = _panel()
    recipe = _recipe(family)
    # At Feb 2, the last published target is Jan 30. Reserve Jan 25-30.
    # At Jan 25, the last published target is Jan 22.
    frozen = recipe.fit(data[data.ds < "2026-01-25"], known=["event"])
    assert frozen.cutoff == pd.Timestamp("2026-01-24")
    frozen.save(tmp_path / "prefix.npz")
    loaded = forecast.load_neural(tmp_path / "prefix.npz")
    calibrated = _evaluate(data, recipe)
    pd.testing.assert_frame_equal(calibrated, _evaluate(data, loaded))
    raw = _evaluate(data, loaded, windows=0)
    assert not calibrated.prediction.equals(raw.prediction)
    assert calibrated.ds.min() == pd.Timestamp("2026-02-02")
    assert calibrated.ds.max() == pd.Timestamp("2026-02-03")
    assert len(calibrated) == 2 * 2 * 41
    if family == "negative_binomial":
        assert (calibrated.prediction % 1 == 0).all()
        assert (calibrated.prediction >= 0).all()
    # Replacing the unreleased bridge must affect neither fitting nor ranks.
    data.loc[data.ds.between("2026-01-31", "2026-02-01"), "y"] = 100000.0
    pd.testing.assert_frame_equal(calibrated, _evaluate(data, recipe))


def test_calibration_release_boundaries():
    """Rejects both in-sample ranks and unreleased historical covariates."""
    pytest.importorskip("torch")
    data = _panel()
    recipe = _recipe()
    overlapping = recipe.fit(data[data.ds < "2026-01-26"], known=["event"])
    assert overlapping.cutoff == pd.Timestamp("2026-01-25")
    with pytest.raises(ValueError, match="Calibration must follow"):
        _evaluate(data, overlapping)
    # The Jan 26 schedule was known in February, but too late for Jan 25.
    data.loc[data.ds == "2026-01-26", "known_at"] = pd.Timestamp("2026-01-25")
    with pytest.raises(ValueError, match="known_at must precede"):
        _evaluate(data, recipe)


def test_calibration_with_no_released_prefix():
    """Requires a usable history at the first retrospective origin."""
    pytest.importorskip("torch")
    data = _panel()
    data.loc[data.ds == "2026-01-01", "available_at"] = pd.Timestamp(
        "2026-01-25"
    )
    with pytest.raises(ValueError, match="Calibration needs released"):
        _evaluate(data, _recipe())


def test_calibrated_quantiles_are_empirical_draws():
    """Preserves integer support through distribution aggregation."""
    pytest.importorskip("torch")
    data = _panel()
    recipe = _recipe("poisson")
    samples = _evaluate(data, recipe)
    levels = [0.1, 0.5, 0.9]
    quantiles = _evaluate(data, recipe, levels=levels)
    expected = np.quantile(
        samples.prediction.to_numpy().reshape(-1, 41),
        levels,
        axis=1,
        method="inverted_cdf",
    )
    np.testing.assert_array_equal(quantiles.prediction, expected.T.ravel())


def test_calibration_respects_total_horizon_without_gap():
    """Checks live sampling without delayed releases or known covariates."""
    pytest.importorskip("torch")
    sampler = forecast.neural_samples(
        _recipe(), calibration_windows=2, num_samples=23
    )
    data = _panel()[["unique_id", "ds", "y"]]
    live = forecast.probabilistic(data, {"net": sampler}, horizon=5)
    assert live.ds.min() == pd.Timestamp("2026-02-04")
    assert len(live) == 5 * 2 * 23
    future = data[data.ds > "2026-01-29"][["unique_id", "ds"]]
    future.attrs["forecast_origin"] = pd.Timestamp("2026-01-29")
    with pytest.raises(ValueError, match="forecast_origin"):
        sampler(data[data.ds <= "2026-01-29"], future, freq="D")


@pytest.mark.parametrize("windows", [-1, 1.5, True])
def test_invalid_calibration_counts(windows):
    """Rejects invalid calibration settings before fitting."""
    with pytest.raises(ValueError, match="calibration_windows"):
        forecast.neural_samples(calibration_windows=windows)


def test_insufficient_samples():
    """A single sample cannot provide a distribution for calibration."""
    with pytest.raises(ValueError, match="two samples"):
        forecast.neural_samples(calibration_windows=1, num_samples=1)


def test_rank_calibration_corrects_each_lead_separately():
    """Pushes probability mass in opposite directions without crossing."""
    paths = np.array([[[2.0, 1, 3, 0], [1, 2, 0, 3]]])
    ranks = np.tile([[[1.0, 0.0]]], (8, 1, 1))
    result = _neural_sampling.adjust_ranks(
        paths, ranks, np.random.default_rng(0)
    )
    np.testing.assert_array_equal(result, [[[3, 3, 3, 3], [0, 0, 0, 0]]])
    ranks = np.tile(np.arange(1, 4)[:, None, None] / 4, (1, 1, 2))
    result = _neural_sampling.adjust_ranks(
        paths, ranks, np.random.default_rng(0)
    )
    np.testing.assert_array_equal(result, paths)


def test_randomized_ranks_for_ties():
    """An all-zero count series should give uniform randomized ranks."""
    ranks = _neural_sampling.randomized_ranks(
        np.zeros(1000), np.zeros((1000, 9)), np.random.default_rng(10)
    )
    np.testing.assert_allclose(
        ranks, np.random.default_rng(10).uniform(size=1000)
    )
