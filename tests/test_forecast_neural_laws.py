# SPDX-License-Identifier: SUL-1.0
"""Checks fitted likelihoods against independent density and sampling laws."""

import importlib

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml import forecast

_NEW = (
    "beta",
    "continuous_bernoulli",
    "cauchy",
    "exponential",
    "gamma",
    "geometric",
    "gumbel",
    "half_normal",
    "log_normal",
    "weibull",
)
_EXISTING = (
    "bernoulli",
    "gaussian",
    "laplace",
    "student_t",
    "negative_binomial",
    "poisson",
)


@pytest.mark.parametrize("family", _NEW)
def test_loss_and_gradient(family):
    """Checks the sign, scale, shape, support and reduction of the loss."""
    torch = pytest.importorskip("torch")
    module = importlib.import_module("falak_ml.forecast._neural_likelihood")
    recipe = forecast.neural(
        "simple_feedforward", context=3, block_size=2, likelihood=family
    )
    network = module.FeedForward(recipe, 0)
    for parameter in network.parameters():
        torch.nn.init.zeros_(parameter)
    torch.nn.init.constant_(network.output[-1].bias[:1], 0.7)
    scale = torch.tensor([[10.0]], dtype=torch.double)
    values = [0, 3] if family == "geometric" else [0.1, 0.7]
    truth = torch.tensor([values], dtype=torch.double)
    loss = network.loss(
        torch.zeros(1, 3, 1),
        torch.zeros(1, 2, 0),
        truth,
        scale,
        reduce=False,
    )
    first = np.log1p(np.exp(0.7)) + 1e-6
    shape = np.log(2) + 1e-6
    amount = 10 * first
    log_prob = {
        "beta": stats.beta.logpdf(values, first, shape),
        "cauchy": stats.cauchy.logpdf(values, loc=0.7, scale=0.03 + np.log(2)),
        "continuous_bernoulli": 0.7 * np.array(values)
        - np.log(np.expm1(0.7) / 0.7),
        "exponential": stats.expon.logpdf(values, scale=amount),
        "gamma": stats.gamma.logpdf(values, shape, scale=amount / shape),
        "geometric": stats.geom.logpmf(values, 1 / (1 + amount), loc=-1),
        "gumbel": stats.gumbel_r.logpdf(
            values, loc=0.7, scale=0.03 + np.log(2)
        ),
        "half_normal": stats.halfnorm.logpdf(values, scale=amount),
        "log_normal": stats.lognorm.logpdf(
            values, shape, scale=10 * np.exp(0.7)
        ),
        "weibull": stats.weibull_min.logpdf(values, shape, scale=amount),
    }[family]
    np.testing.assert_allclose(loss.detach().numpy()[0], -log_prob, atol=1e-6)
    loss.mean().backward()
    gradients = network.output[-1].bias.grad
    assert torch.isfinite(gradients).all() and torch.all(gradients != 0)


def _frame(family):
    """Makes two unequal histories with distinct scales and end dates."""
    values = np.arange(24) % 6 + 1
    if family in {"beta", "continuous_bernoulli"}:
        values = values / 7
    if family == "bernoulli":
        values %= 2
    other = values[::-1] if values.max() <= 1 else values * 3
    frame = pd.DataFrame(
        {
            "unique_id": np.repeat(["b", "a"], 24),
            "ds": list(pd.date_range("2026-01-01", periods=24)) * 2,
            "y": np.r_[values, other].astype(float),
        }
    )
    return frame.drop(index=[0, 1, 2, 47])


def _fit(data, family, architecture="deepar"):
    """Trains a small network for two epochs."""
    return forecast.neural(
        architecture,
        likelihood=family,
        context=4,
        block_size=2,
        epochs=2,
        hidden_size=8,
    ).fit(data)


def _conditional(family, rows):
    """Recomputes each point forecast solely from its parameters."""
    if family == "beta":
        return stats.beta.mean(rows.concentration1, rows.concentration0)
    if family == "continuous_bernoulli":
        logit = np.log(rows.probs / (1 - rows.probs))
        return 1 + 1 / np.expm1(logit) - 1 / logit
    if family == "exponential":
        return 1 / rows.rate
    if family == "gamma":
        return rows.concentration / rows.rate
    if family == "geometric":
        return stats.geom.mean(rows.probs, loc=-1)
    if family == "gumbel":
        return stats.gumbel_r.mean(rows["loc"], rows.scale)
    if family == "half_normal":
        return stats.halfnorm.mean(scale=rows.scale)
    if family == "log_normal":
        return stats.lognorm.mean(rows.scale, scale=np.exp(rows["loc"]))
    if family == "weibull":
        return stats.weibull_min.mean(rows.concentration, scale=rows.scale)
    if family == "negative_binomial":
        return stats.nbinom.mean(rows.total_count, 1 - rows.probs)
    if family == "bernoulli":
        return rows.probs
    if family == "poisson":
        return rows.rate
    if family == "student_t":
        assert (rows.df > 2).all()
    assert (rows.scale > 0).all()
    return rows["loc"]


@pytest.mark.parametrize("family", [*_EXISTING, *_NEW])
def test_report_on_unequal_history_and_reload(family, tmp_path):
    """Tests correct units and alignment across bridges and recursive blocks."""
    pytest.importorskip("torch")
    data = _frame(family)
    fitted = _fit(data, family)
    rows = fitted.predict_parameters(data, horizon=3)
    assert rows.likelihood.tolist() == [family] * 6
    assert rows.ds.min() > data.ds.max()
    pd.testing.assert_frame_equal(
        rows[["unique_id", "ds", "prediction"]],
        fitted.predict(data, horizon=3),
    )
    np.testing.assert_allclose(
        rows.prediction, _conditional(family, rows), rtol=1e-5, atol=1e-7
    )
    fitted.save(tmp_path / "model.npz")
    loaded = forecast.load_neural(tmp_path / "model.npz")
    pd.testing.assert_frame_equal(
        rows, loaded.predict_parameters(data, horizon=3)
    )


def _cdf(family, row, samples):
    """Computes CDF values using SciPy's conventions."""
    if family == "beta":
        return stats.beta.cdf(samples, row.concentration1, row.concentration0)
    if family == "continuous_bernoulli":
        logit = np.log(row.probs / (1 - row.probs))
        return np.expm1(samples * logit) / np.expm1(logit)
    if family == "cauchy":
        return stats.cauchy.cdf(samples, row.loc, row.scale)
    if family == "exponential":
        return stats.expon.cdf(samples, scale=1 / row.rate)
    if family == "gamma":
        return stats.gamma.cdf(samples, row.concentration, scale=1 / row.rate)
    if family == "gumbel":
        return stats.gumbel_r.cdf(samples, row.loc, row.scale)
    if family == "half_normal":
        return stats.halfnorm.cdf(samples, scale=row.scale)
    if family == "log_normal":
        return stats.lognorm.cdf(samples, row.scale, scale=np.exp(row.loc))
    return stats.weibull_min.cdf(samples, row.concentration, scale=row.scale)


@pytest.mark.parametrize("family", _NEW)
def test_sampling_matches_fitted_parameters(family):
    """Detects incorrect tails, support, shifts or CDF inversion."""
    pytest.importorskip("torch")
    data = _frame(family).query("unique_id == 'a'")
    fitted = _fit(data, family, "mlp")
    rows = fitted.predict_parameters(data, horizon=1)
    row = next(rows.itertuples())
    draws = fitted.predict_samples(
        data, horizon=1, num_samples=2048, seed=94
    ).prediction.to_numpy()
    if family == "geometric":
        assert (draws >= 0).all() and (draws % 1 == 0).all()
        expected = stats.geom.cdf(np.arange(20), row.probs, loc=-1)
        observed = (draws[:, None] <= np.arange(20)).mean(axis=0)
        np.testing.assert_allclose(observed, expected, atol=0.045)
    else:
        probabilities = _cdf(family, row, draws)
        assert stats.kstest(probabilities, "uniform").statistic < 0.045


@pytest.mark.parametrize(
    "family,value",
    [
        ("beta", 0),
        ("beta", 1),
        ("continuous_bernoulli", 1.1),
        ("exponential", -0.01),
        ("gamma", 0),
        ("geometric", 1.5),
        ("half_normal", -1),
        ("log_normal", 0),
        ("weibull", 0),
    ],
)
def test_invalid_observation(family, value):
    """Rejects observations outside the fitted likelihood's support."""
    pytest.importorskip("torch")
    data = _frame(family)
    fitted = _fit(data, family)
    data.loc[data.ds == data.ds.max(), "y"] = value
    with pytest.raises(ValueError, match=family):
        _fit(data, family)
    with pytest.raises(ValueError, match=family):
        fitted.predict_parameters(data, horizon=1)


@pytest.mark.parametrize("family", [None, "quantile"])
def test_no_parametric_law(family):
    """Guards against interpreting a point or quantile as a parameter."""
    pytest.importorskip("torch")
    data = _frame(family)
    fitted = _fit(data, family, "mlp")
    with pytest.raises(ValueError, match="parametric"):
        fitted.predict_parameters(data, horizon=1)
