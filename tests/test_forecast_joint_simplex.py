# SPDX-License-Identifier: SUL-1.0
"""Dirichlet density, sampling law, support checks and share forecasts."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml import forecast

torch = pytest.importorskip("torch")
simplex = pytest.importorskip("falak_ml.forecast._joint_neural_simplex")


def _shares(size=60, seed=4):
    """Makes three shares with weekly movement and a slow trend."""
    steps = np.arange(size)
    amounts = np.stack(
        [
            40 + 10 * np.sin(steps * 2 * np.pi / 7),
            np.full(size, 30.0),
            np.linspace(20, 45, size),
        ]
    )
    amounts *= np.random.default_rng(seed).uniform(0.95, 1.05, amounts.shape)
    dates = pd.date_range("2025", periods=size)
    return pd.DataFrame(
        {
            "ds": np.tile(dates, 3),
            "unique_id": np.repeat(["a", "b", "c"], size),
            "y": (amounts / amounts.sum(axis=0)).ravel(),
        }
    )


def _fit(data, architecture="gru", **settings):
    options = {"context": 7, "block_size": 3, "epochs": 2} | settings
    return forecast.joint_neural(
        architecture, likelihood="dirichlet", **options
    ).fit(data)


def test_density_matches_scipy():
    alpha = np.array([[1.4, 2.0, 0.8], [30.0, 5.0, 12.0]])
    observed = np.array([[0.2, 0.7, 0.1], [0.6, 0.15, 0.25]])
    expected = [
        -stats.dirichlet.logpdf(x, a) / 3
        for x, a in zip(observed, alpha, strict=True)
    ]
    variable = torch.tensor(alpha, requires_grad=True)
    loss = simplex.loss(variable, torch.tensor(observed))
    assert loss.item() == pytest.approx(np.mean(expected))
    loss.backward()
    assert torch.isfinite(variable.grad).all()
    weights = torch.tensor([[2.0] * 3, [0.0] * 3])
    weighted = simplex.loss(variable, torch.tensor(observed), weights)
    assert weighted.item() == pytest.approx(expected[0])


def test_draws_follow_the_law():
    alpha = np.array([0.3, 2.0, 5.0])
    generator = torch.Generator().manual_seed(8)
    batch = torch.tensor(alpha).expand(4000, 1, 3)
    draws = simplex.draw(batch, generator)[:, 0].numpy()
    np.testing.assert_allclose(draws.sum(axis=1), 1.0)
    for column, first in enumerate(alpha):
        marginal = stats.beta(first, alpha.sum() - first)
        assert stats.kstest(draws[:, column], marginal.cdf).pvalue > 0.01
    expected = simplex.covariance(torch.tensor(alpha)).numpy()
    np.testing.assert_allclose(np.cov(draws.T), expected, atol=0.003)


@pytest.mark.parametrize("architecture", ["gru", "mlp", "dlinear", "nlinear"])
def test_shares_stay_on_the_simplex(architecture, tmp_path):
    data = _shares()
    model = _fit(data, architecture, validation_windows=1, patience=1)
    points = model.predict(data, horizon=5)
    np.testing.assert_allclose(points.groupby("ds").prediction.sum(), 1.0)
    paths = model.predict_samples(data, horizon=5, num_samples=20, seed=3)
    assert (paths.prediction > 0).all()
    totals = paths.groupby(["ds", "sample"]).prediction.sum()
    np.testing.assert_allclose(totals, 1.0)
    model.save(tmp_path / "shares.npz")
    loaded = forecast.load_joint_neural(tmp_path / "shares.npz")
    pd.testing.assert_frame_equal(loaded.predict(data, horizon=5), points)


def test_parameters_agree_with_samples():
    data = _shares()
    model = _fit(data)
    rows = model.predict_parameters(data, horizon=2)
    own = rows[rows.unique_id == rows.other_id]
    expected = own["loc"] * (1 - own["loc"]) / (own.concentration + 1)
    np.testing.assert_allclose(own.covariance, expected)
    assert (rows[rows.unique_id != rows.other_id].correlation < 0).all()
    paths = model.predict_samples(data, horizon=2, num_samples=4000, seed=1)
    spread = paths.groupby(["unique_id", "ds"]).prediction.std().to_numpy()
    np.testing.assert_allclose(spread, own.stddev, rtol=0.06)


def test_training_beats_repeating_the_last_shares():
    """A clear weekly cycle must be learned through the density alone."""
    data = _shares(120)
    model = _fit(
        data[data.ds < "2025-04-17"], epochs=40, learning_rate=0.01, seed=1
    )
    report = forecast.backtest(data, {"shares": model}, horizon=3, windows=4)
    errors = (report.actual - report.prediction).abs()
    history = data.pivot(index="ds", columns="unique_id", values="y")
    previous = report.apply(
        lambda row: history.loc[: row.origin, row.unique_id].iloc[-1], axis=1
    )
    assert errors.mean() < 0.8 * (report.actual - previous).abs().mean()


@pytest.mark.parametrize("change", [("y", 0.0), ("y", 0.5)])
def test_rejects_targets_that_are_not_shares(change):
    data = _shares()
    data.loc[4, change[0]] = change[1]
    with pytest.raises(ValueError, match="sum to 1"):
        _fit(data)


def test_is_reserved_for_joint_models():
    with pytest.raises(ValueError, match="Unknown neural likelihood"):
        forecast.neural("gru", likelihood="dirichlet")
    with pytest.raises(ValueError, match="Joint likelihood"):
        forecast.joint_neural(likelihood="gumbel")
