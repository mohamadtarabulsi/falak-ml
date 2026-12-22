# SPDX-License-Identifier: SUL-1.0
"""Joint density, cross-target tail dependence and conditional moments."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml import forecast
from falak_ml.forecast.panel import prepare

torch = pytest.importorskip("torch")
backend = pytest.importorskip("falak_ml.forecast._joint_neural_backend")
elliptical = pytest.importorskip("falak_ml.forecast._joint_neural_elliptical")


def _data(size=34):
    dates = pd.date_range("2025", periods=size)
    return pd.DataFrame(
        {
            "ds": np.tile(dates, 2),
            "unique_id": np.repeat(["east", "west"], size),
            "y": np.sin(np.arange(2 * size)),
        }
    )


def test_student_density():
    """Compare two distinct three-dimensional distributions with SciPy."""
    lower = np.array([[1.2, 0, 0], [-0.3, 1.8, 0], [0.2, 0.9, 0.7]])
    errors = np.array([[2.7, -1.5, 1.0], [-0.3, 3.4, -5.2]])
    degrees = np.array([2.3, 11.5])
    expected = [
        -stats.multivariate_t.logpdf(x, shape=lower @ lower.T, df=df) / 3
        for x, df in zip(errors, degrees, strict=True)
    ]
    white = torch.tensor(np.linalg.solve(lower, errors.T).T, requires_grad=True)
    log_scale = torch.tensor(np.log(lower.diagonal()), requires_grad=True)
    df = torch.tensor(degrees, requires_grad=True)
    loss = elliptical.student_loss(df, white, log_scale)
    assert loss.item() == pytest.approx(np.mean(expected))
    loss.backward()
    for variable in (white, log_scale, df):
        assert torch.isfinite(variable.grad).all()
        assert variable.grad.abs().sum() > 0


def _constant_head(data, likelihood, off_diagonal):
    """Choose a known Cholesky factor under unequal local series scales."""
    model = forecast.joint_neural(
        context=4, epochs=1, likelihood=likelihood, batch_size=1024
    ).fit(data)
    history, future = prepare(data).window(
        data.ds.max() + pd.Timedelta(days=1), 1, include_releases=True
    )
    _, network = model.prepare_network(history, future, freq="D")
    for parameter in network.parameters():
        parameter.zero_()
    network.head[-1].bias[3] = off_diagonal
    if likelihood == "student_t":
        network.head[-1].bias[5] = 5.0
    return model


@pytest.mark.parametrize("likelihood", ["student_t", "gaussian"])
def test_conditional_covariance(likelihood):
    """Check units, labels and simulations against a known distribution."""
    data = _data()
    data["y"] = np.where(data.unique_id.eq("east"), 1.5, 3.0)
    model = _constant_head(data, likelihood, 1.0)
    report = model.predict_parameters(data, horizon=1)
    diag = np.log(2) + 0.05
    lower = np.array([[diag, 0], [np.tanh(1) / np.sqrt(2), diag]])
    factor = np.diag([1.5, 3.0]) @ lower
    covariance = factor @ factor.T
    if likelihood == "student_t":
        df = 2.1 + np.logaddexp(0, 5)
        np.testing.assert_allclose(report["df"], df)
        covariance *= df / (df - 2)
    else:
        assert "df" not in report
    observed = report.pivot(
        index="unique_id", columns="other_id", values="covariance"
    )
    assert list(observed.columns) == list(observed.index) == ["east", "west"]
    np.testing.assert_allclose(observed, covariance, rtol=1e-6)
    stddev = np.sqrt(covariance.diagonal())
    np.testing.assert_allclose(report["stddev"], stddev.repeat(2), rtol=1e-6)
    corr = covariance / np.outer(stddev, stddev)
    np.testing.assert_allclose(report["correlation"], corr.ravel(), rtol=1e-6)
    rng = torch.random.get_rng_state()
    samples = model.predict_samples(data, horizon=1, num_samples=12000)
    paths = samples.pivot(
        index="sample", columns="unique_id", values="prediction"
    )
    np.testing.assert_allclose(paths.cov(), covariance, rtol=0.065)
    assert torch.equal(rng, torch.random.get_rng_state())


def test_shared_student_shocks():
    """A diagonal scale decorrelates levels, leaving common tail shocks."""
    data = _data().assign(y=0.0)
    model = _constant_head(data, "student_t", 0.0)
    samples = model.predict_samples(data, horizon=1, num_samples=14000)
    paths = samples.pivot(
        index="sample", columns="unique_id", values="prediction"
    )
    assert abs(paths.corr().iloc[0, 1]) < 0.05
    assert (paths**2).corr().iloc[0, 1] > 0.08


def test_mixed_inputs_transfer_and_replay(tmp_path):
    """Filtering, rollout and replay agree across a delayed publication gap."""
    data = _data()
    data["sale"] = np.arange(len(data)) % 4
    data["known_at"] = pd.Timestamp("2024-12-01")
    data["traffic"] = np.cos(np.arange(len(data)))
    data["area"] = np.where(data.unique_id.eq("east"), 150, 75)
    data["kind"] = np.where(data.unique_id.eq("east"), "outlet", "store")
    data["available_at"] = data.ds + pd.to_timedelta(
        data.unique_id.eq("west").astype(int) * 2, unit="D"
    )
    future = data.loc[
        data.ds.dt.month == 2, ["unique_id", "ds", "sale", "known_at"]
    ]
    train = data[data.ds.dt.month == 1].copy()
    recipe = forecast.joint_neural(
        "lstm",
        likelihood="student_t",
        context=5,
        block_size=3,
        roll_size=2,
        epochs=2,
        validation_windows=1,
    )
    parent = recipe.fit(
        train[train.ds.dt.day <= 20],
        known=["sale"],
        past=["traffic"],
        static=["area"],
        categorical=["kind"],
    )
    fit = parent.fine_tune(train, new_only=True)
    assert fit.schema.end == pd.Timestamp("2025-01-29")
    kwargs = dict(horizon=3, future=future)
    report = fit.predict_parameters(train, **kwargs)
    assert len(report) == 12
    assert (report["df"] > 2).all()
    assert report.groupby("ds")["df"].nunique().eq(1).all()
    assert report.ds.min() == future.ds.min()
    local = report.loc[report.unique_id == report.other_id]
    points = fit.predict(train, **kwargs)
    merged = local.merge(points, on=["ds", "unique_id"], validate="1:1")
    assert len(merged) == 6
    np.testing.assert_allclose(merged["loc"], merged.prediction)
    np.testing.assert_allclose(merged["stddev"] ** 2, merged["covariance"])
    changed = fit.predict_parameters(
        train, horizon=3, future=future.assign(sale=9)
    )
    assert not np.allclose(report["df"], changed["df"])
    with pytest.raises(ValueError, match="known_at"):
        fit.predict_parameters(
            train, horizon=3, future=future.assign(known_at=future.ds)
        )
    archive = tmp_path / "model.npz"
    fit.save(archive)
    thawed = forecast.load_joint_neural(archive)
    train.loc[train.ds > fit.schema.end, ["y", "traffic"]] = -9999
    shuffled = train.sample(frac=1.0, random_state=23)
    pd.testing.assert_frame_equal(
        report, thawed.predict_parameters(shuffled, **kwargs)
    )
    kwargs.update(num_samples=15, seed=25)
    pd.testing.assert_frame_equal(
        fit.predict_samples(train, **kwargs),
        thawed.predict_samples(shuffled, **kwargs),
    )


def test_rolling_samples_and_point_guard():
    data = _data()
    recipe = forecast.joint_neural(
        likelihood="student_t", context=4, block_size=2, epochs=1
    )
    draws = forecast.probabilistic(
        data,
        {"joint": forecast.joint_neural_samples(recipe, num_samples=6)},
        horizon=2,
        windows=2,
    )
    assert len(draws) == 2 * 2 * 2 * 6
    assert draws["origin"].nunique() == 2
    fit = forecast.joint_neural(likelihood=None, context=4, epochs=1).fit(data)
    with pytest.raises(ValueError, match="no distribution"):
        fit.predict_parameters(data, horizon=1)
