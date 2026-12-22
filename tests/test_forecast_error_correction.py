# SPDX-License-Identifier: SUL-1.0
"""Numerical and release-clock checks for vector error correction."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import error_correction as ec


def _walk():
    """Three sensors share a moving level and two different driver paths."""
    rng = np.random.default_rng(47)
    level = rng.normal(size=(130, 1)).cumsum(axis=0)
    drivers = rng.normal(size=(130, 2))
    values = (
        level * [1, 2, -0.8]
        + [12, 7, 16]
        + rng.normal(scale=0.3, size=(130, 3))
        + drivers[:, [0, 0, 1]]
    )
    frame = pd.concat(
        [
            pd.DataFrame(
                {
                    "ds": pd.date_range("2024-01-01", periods=len(values)),
                    "unique_id": name,
                    "y": values[:, i],
                    "u": drivers[:, i // 2],
                }
            )
            for i, name in enumerate("abc")
        ]
    )
    return frame, values, drivers


def _panels(frame):
    history = frame[frame.index < 124]
    return history, frame[frame.index >= 124].drop(columns="y")


@pytest.mark.parametrize(
    "lags,rank,deterministic,controls",
    [
        (0, 1, "n", False),
        (0, 2, "ci", True),
        (1, 1, "co", True),
        (1, 2, "ci", False),
        (2, 2, "n", True),
        (2, 1, "ci", True),
    ],
)
def test_reference(lags, rank, deterministic, controls):
    """Compare multi-step means and marginal bands with statsmodels."""
    reference = pytest.importorskip("statsmodels.tsa.vector_ar.vecm")
    frame, values, drivers = _walk()
    fit = reference.VECM(
        values[:-6],
        exog=drivers[:-6] if controls else None,
        k_ar_diff=lags,
        coint_rank=rank,
        deterministic=deterministic,
    ).fit()
    mean, low, high = fit.predict(
        steps=6, alpha=0.1, exog_fc=drivers[-6:] if controls else None
    )
    options = dict(lags=lags, rank=rank, deterministic=deterministic)
    if not controls:
        frame = frame.drop(columns="u")
    history, future = _panels(frame.sample(frac=1, random_state=5))
    rows = future.index.to_numpy() - 124
    columns = future.unique_id.map({key: i for i, key in enumerate("abc")})
    point = ec.vecm(**options)(history, future, freq="D")
    pd.testing.assert_frame_equal(
        point.drop(columns="prediction"),
        future[["unique_id", "ds"]].reset_index(drop=True),
    )
    np.testing.assert_allclose(point.prediction, mean[rows, columns], atol=1e-8)
    levels = (0.95, 0.5, 0.05)
    result = ec.vecm_quantiles(**options, quantiles=levels)(
        history, future, freq="D"
    )
    np.testing.assert_array_equal(result["quantile"], np.tile(levels, 18))
    expected = np.stack((high, mean, low), axis=2)
    np.testing.assert_allclose(
        result.prediction, expected[rows, columns].ravel(), atol=1e-8
    )


def test_reference_joint_paths():
    """Replay innovations through an independently estimated VAR recursion."""
    reference = pytest.importorskip("statsmodels.tsa.vector_ar.vecm")
    frame, values, drivers = _walk()
    fit = reference.VECM(
        values[:-6],
        exog=drivers[:-6],
        k_ar_diff=2,
        coint_rank=2,
        deterministic="ci",
    ).fit()
    mean = fit.predict(steps=6, exog_fc=drivers[-6:])
    shocks = np.random.default_rng(17).standard_normal((6, 10, 3))
    errors = shocks @ np.linalg.cholesky(fit.sigma_u).T
    for step in range(1, 6):
        for lag, coefficient in enumerate(fit.var_rep[:step], start=1):
            errors[step] += errors[step - lag] @ coefficient.T
    expected = mean[:, None, :] + errors
    model = ec.vecm_samples(rank=2, lags=2, num_samples=10, seed=17)
    draws = model(*_panels(frame), freq="D").sort_values(
        ["ds", "sample", "unique_id"]
    )
    np.testing.assert_allclose(draws.prediction, expected.ravel(), atol=1e-8)


def test_marginals_and_dependence():
    """Sample means, widths and dependence on the original target scale."""
    frame, _, _ = _walk()
    inputs = _panels(frame)
    quantiles = ec.vecm_quantiles(rank=2)(*inputs, freq="D")
    point = ec.vecm(rank=2)(*inputs, freq="D")
    model = ec.vecm_samples(rank=2, num_samples=5000)
    draws = model(*inputs, freq="D").prediction.to_numpy().reshape(3, 6, -1)
    np.testing.assert_allclose(
        point.prediction, quantiles.prediction.to_numpy()[1::3]
    )
    np.testing.assert_allclose(
        draws.mean(axis=2).ravel(), point.prediction, atol=0.2
    )
    empirical = np.quantile(draws, [0.05, 0.5, 0.95], axis=2)
    np.testing.assert_allclose(
        empirical.transpose(1, 2, 0).ravel(), quantiles.prediction, atol=0.4
    )
    assert np.corrcoef(draws[0, -1], draws[0, -2])[0, 1] > 0.75
    assert np.corrcoef(draws[0, -1], draws[2, -1])[0, 1] < -0.75


def test_delayed():
    """Run through a reporting delay and reject unavailable future features."""
    data, _, _ = _walk()
    model = ec.vecm_samples(rank=2, num_samples=7, seed=4)
    direct = model(*_panels(data), freq="D")
    data["available_at"] = data.ds + pd.Timedelta(2, "D")
    data["known_at"] = data.ds - pd.Timedelta(6, "D")

    def run():
        return forecast.probabilistic(
            data, {"m": model}, known=("u",), horizon=(1, 4), windows=1
        )

    result = run()
    assert result.bridge.eq(2).all()
    expected = direct[direct.ds.isin(data.ds.unique()[[126, 129]])]
    keys = ["ds", "sample", "unique_id"]
    np.testing.assert_allclose(
        result.sort_values(keys).prediction,
        expected.sort_values(keys).prediction,
    )
    data.loc[data.index >= 124, "y"] = 1e10
    pd.testing.assert_frame_equal(
        result.drop(columns="actual"), run().drop(columns="actual")
    )
    data.loc[data.index == 124, "known_at"] = data.ds.max()
    with pytest.raises(ValueError, match="known_at"):
        run()


def test_bad_panel():
    """Reject unidentifiable or ambiguous designs and impossible orders."""
    history, future = _panels(_walk()[0])
    with pytest.raises(ValueError, match="future panel"):
        ec.vecm_quantiles()(history, None, freq="D")
    with pytest.raises(ValueError, match="smaller"):
        ec.vecm(rank=3)(history, future, freq="D")
    with pytest.raises(ValueError, match="Insufficient"):
        ec.vecm(lags=130)(history, future, freq="D")
    with pytest.raises(ValueError, match="Insufficient"):
        ec.vecm(lags=40)(history, future, freq="D")
    with pytest.raises(ValueError, match="independent"):
        ec.vecm()(history.assign(y=1.0), future, freq="D")
    with pytest.raises(ValueError, match="stay shared"):
        ec.vecm()(
            history,
            future.assign(u=future.u + future.unique_id.eq("a")),
            freq="D",
        )
    with pytest.raises(ValueError, match="numerical"):
        ec.vecm()(history.assign(y=history.y * 1e200), future, freq="D")


@pytest.mark.parametrize(
    "factory,options",
    [
        (ec.vecm, {"rank": 0}),
        (ec.vecm, {"lags": True}),
        (ec.vecm, {"lags": -1}),
        (ec.vecm, {"deterministic": "auto"}),
        (ec.vecm_samples, {"num_samples": 0}),
        (ec.vecm_samples, {"seed": -1}),
        (ec.vecm_quantiles, {"quantiles": None}),
        (ec.vecm_quantiles, {"quantiles": (0.5, 0.5)}),
    ],
)
def test_options(factory, options):
    with pytest.raises(ValueError):
        factory(**options)
