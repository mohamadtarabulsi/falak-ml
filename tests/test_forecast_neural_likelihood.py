# SPDX-License-Identifier: SUL-1.0
"""Checks support, training losses, sampling laws and saved neural forecasts."""

import importlib

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml import forecast
from falak_ml.forecast.neural import NEURAL_MODELS

_FAMILIES = ["laplace", "student_t", "negative_binomial", "poisson", "quantile"]
_COUNTS = ["negative_binomial", "poisson"]


def _panel():
    """Pairs a series with frequent zeros with a higher-volume series."""
    frame = pd.DataFrame(
        {
            "ds": list(pd.date_range("2026-01-01", periods=37)) * 2,
            "unique_id": np.repeat(["b", "a"], 37),
            "y": np.r_[np.arange(37) % 3, 40 + np.arange(37) % 7].astype(float),
        }
    )
    return (
        frame[frame.ds < "2026-02-02"].copy(),
        frame.loc[frame.ds >= "2026-02-02", ["unique_id", "ds"]],
    )


@pytest.mark.parametrize(
    "name",
    [
        "simple_feedforward",
        "deepar",
        "wavenet",
        "nbeats_interpretable",
        "tft",
        "ar_gru",
    ],
)
@pytest.mark.parametrize("family", _FAMILIES)
def test_probabilistic_roundtrip(name, family, tmp_path):
    """Checks real optimization, cross-block feedback and sample aggregation."""
    torch = pytest.importorskip("torch")
    history, future = _panel()
    model = forecast.neural(
        name,
        likelihood=family,
        epochs=2,
        context=6,
        block_size=3,
        hidden_size=8,
    ).fit(history)
    seed = torch.random.get_rng_state()
    point = model(history, future, freq="D")
    assert np.isfinite(point.prediction).all()
    if family in _COUNTS:
        assert (point.prediction > 0).all()
    path = tmp_path / "checkpoint.npz"
    model.save(path)
    loaded = forecast.load_neural(path)
    assert loaded.recipe == model.recipe
    pd.testing.assert_frame_equal(point, loaded(history, future, freq="D"))

    def draw(net, *, quantiles=None, seed=7):
        sampler = forecast.neural_samples(
            net, num_samples=131, seed=seed, quantiles=quantiles
        )
        return sampler(history, future, freq="D")

    rows = draw(model)
    pd.testing.assert_frame_equal(rows, draw(loaded))
    assert not rows.equals(draw(loaded, seed=8))
    assert torch.equal(seed, torch.random.get_rng_state())
    assert len(rows) == len(future) * 131
    assert rows["sample"].tolist() == list(range(131)) * len(future)
    assert np.isfinite(rows.prediction).all()
    method = "linear"
    if family in _COUNTS:
        assert (rows.prediction >= 0).all()
        assert (rows.prediction % 1 == 0).all()
        method = "inverted_cdf"
    levels = [0.91, 0.17, 0.5]
    quantiles = draw(loaded, quantiles=levels)
    assert quantiles["quantile"].tolist() == levels * len(future)
    expected = np.quantile(
        rows.prediction.to_numpy().reshape(-1, 131),
        levels,
        axis=1,
        method=method,
    )
    np.testing.assert_allclose(quantiles.prediction, expected.T.ravel())


@pytest.mark.parametrize("family", [*_FAMILIES, "gaussian", "bernoulli"])
def test_loss_matches_reference(family):
    """Compares a training block with independent reference laws."""
    torch = pytest.importorskip("torch")
    module = importlib.import_module("falak_ml.forecast._neural_likelihood")
    levels = [0.8, 0.5, 0.2, 0.1] if family == "quantile" else None
    recipe = forecast.neural(
        "simple_feedforward",
        likelihood=family,
        context=3,
        block_size=2,
        quantile_levels=levels,
    )
    network = module.FeedForward(recipe, 0)
    for parameter in network.parameters():
        torch.nn.init.zeros_(parameter)
    scale = torch.tensor([[10.0]], dtype=torch.double)
    actual = torch.tensor([[1.0, 3.0]], dtype=torch.double)
    if family == "bernoulli":
        actual = torch.tensor([[1.0, 1.0]], dtype=torch.double)
    loss = network.loss(
        torch.zeros(1, 3, 1), torch.zeros(1, 2, 0), actual, scale
    )
    offset = np.log(2)
    spread = offset + 0.03
    mean = (offset + 1e-6) * 10
    size = offset + 1e-4
    if family == "poisson":
        expected = -stats.poisson.logpmf(actual.numpy(), mean).mean()
    elif family == "negative_binomial":
        expected = -stats.nbinom.logpmf(
            actual.numpy(), size, size / (size + mean)
        ).mean()
    elif family == "student_t":
        expected = -stats.t.logpdf(
            actual.numpy(), 2.01 + offset, scale=spread
        ).mean()
    elif family == "laplace":
        expected = -stats.laplace.logpdf(actual.numpy(), scale=spread).mean()
    elif family == "bernoulli":
        expected = np.log(2)
    elif family == "gaussian":
        expected = -stats.norm.logpdf(actual.numpy(), scale=spread).mean()
    else:
        assert recipe.quantile_levels == tuple(sorted(levels))
        expected = np.mean(levels) * 2
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert any(p.grad.abs().sum() > 0 for p in network.parameters())


@pytest.mark.parametrize("family", _COUNTS)
def test_count_distribution_moments(family):
    """Detects swapped probability conventions and unintended rescaling."""
    torch = pytest.importorskip("torch")
    module = importlib.import_module("falak_ml.forecast._neural_likelihood")
    recipe = forecast.neural(
        "simple_feedforward", likelihood=family, context=3, hidden_size=4
    )
    network = module.FeedForward(recipe, 0)
    for parameter in network.parameters():
        torch.nn.init.zeros_(parameter)
    size = 32768
    inputs = (
        torch.zeros(size, 3, 1),
        torch.zeros(size, 1, 0),
        torch.full((size, 1), 10.0, dtype=torch.double),
    )
    mean = (np.log(2) + 1e-6) * 10
    variance = mean
    if family == "negative_binomial":
        variance += mean**2 / (np.log(2) + 1e-4)
    with torch.inference_mode():
        assert network(*inputs).mean().item() == pytest.approx(mean)
        samples = network(*inputs, np.random.default_rng(707)).numpy()
    assert samples.mean() == pytest.approx(mean, rel=0.03)
    assert samples.var() == pytest.approx(variance, rel=0.08)


@pytest.mark.parametrize("family", _COUNTS)
@pytest.mark.parametrize("invalid", [-1, 0.02])
def test_reject_invalid_counts_in_training_and_prediction(family, invalid):
    """Enforces count support even when the bad row is outside the context."""
    pytest.importorskip("torch")
    history, future = _panel()
    recipe = forecast.neural("deepar", likelihood=family, epochs=1)
    fitted = recipe.fit(history)
    history.loc[0, "y"] = invalid
    with pytest.raises(ValueError, match="nonnegative integer"):
        recipe.fit(history)
    for predictor in (fitted, forecast.neural_samples(fitted)):
        with pytest.raises(ValueError, match="nonnegative integer"):
            predictor(history, future, freq="D")


@pytest.mark.parametrize(
    "architecture, family, levels, message",
    [
        ("mlp", "bad", None, "Unknown neural"),
        ("mlp", None, [0.5], "quantile_levels requires"),
        ("deepar", "bad", None, "Unknown neural"),
        ("deepar", "quantile", [0.1, 0.9], "including 0.5"),
        ("deepar", "quantile", [0.5], "at least two"),
        ("wavenet", None, [0.5, 0.7], "quantile_levels requires"),
    ],
)
def test_incompatible_likelihoods(architecture, family, levels, message):
    """Checks model settings without importing the optional backend."""
    with pytest.raises(ValueError, match=message):
        forecast.neural(architecture, likelihood=family, quantile_levels=levels)


@pytest.mark.parametrize("name", sorted(NEURAL_MODELS))
def test_probabilities_and_binary_samples(name, tmp_path):
    """Every architecture can learn probabilities and draw binary outcomes."""
    pytest.importorskip("torch")
    history, future = _panel()
    recipe = forecast.neural(
        name,
        likelihood="bernoulli",
        context=6,
        block_size=3,
        epochs=1,
        hidden_size=8,
    )
    with pytest.raises(ValueError, match="binary"):
        recipe.fit(history)
    history["y"] %= 2
    model = recipe.fit(history)
    point = model(history, future, freq="D")
    assert point.prediction.between(0, 1).all()
    path = tmp_path / "event.npz"
    model.save(path)
    loaded = forecast.load_neural(path)
    pd.testing.assert_frame_equal(point, loaded(history, future, freq="D"))
    sampler = forecast.neural_samples(loaded, num_samples=20, seed=8)
    samples = sampler(history, future, freq="D")
    assert set(samples.prediction) == {0, 1}
    history.loc[0, "y"] = -1
    with pytest.raises(ValueError, match="binary"):
        sampler(history, future, freq="D")
