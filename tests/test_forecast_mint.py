# SPDX-License-Identifier: SUL-1.0
"""Verify learned reconciliation against independent batch projections."""

import datetime

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.sample_hierarchy import reconcile_samples

_GROUPS = {"all": ["east", "west"]}
_METHODS = ["mint_cov", "mint_shrink", "wls_var", "wls_struct", "mint"]
_INDEX = ["model", "horizon", "origin", "unique_id"]
_SUMS = np.array([[1, 1], [1, 0], [0, 1]])


@pytest.fixture(scope="module", name="run")
def _run():
    """Varies bias, scale and correlation by model and lead."""
    rng = np.random.default_rng(101)
    grid = pd.MultiIndex.from_product(
        [
            ["north", "south"],
            [1, 2],
            pd.date_range("2025-01-01", periods=18),
            ["all", "east", "west"],
        ],
        names=_INDEX,
    ).to_frame(index=False)
    grid["ds"] = grid.origin + pd.to_timedelta(grid.horizon - 1, unit="D")
    errors = rng.normal(size=(len(grid) // 3, 3)) @ np.array(
        [[3.0, 1.5, -1.0], [0, 0.5, 0.2], [0, 0, 1.0]]
    )
    errors *= np.linspace(1.0, 5.0, len(errors))[:, None]
    base = np.tile([101.0, 102.0, -2.0], len(errors))
    grid["prediction"] = base + errors.ravel()
    future = grid.loc[grid.origin == grid.origin.max()].copy()
    past = grid.loc[
        grid.ds < future.origin.min() - datetime.timedelta(days=1)
    ].copy()
    past = past.loc[past.origin < past.origin.max()].copy()
    past["actual"] = past.unique_id.map(
        {"all": 30.0, "east": 10.0, "west": 20.0}
    )
    past["available_at"] = past.ds
    delayed = (past.unique_id == "west") & (past.ds.dt.day % 4 == 0)
    past.loc[delayed, "available_at"] += datetime.timedelta(days=6)
    return forecast.Run(
        backtest=past.sample(frac=1, random_state=9),
        future=future.sample(frac=1, random_state=8),
        leaderboard=forecast.scores(past),
    )


def _covariance(residuals, method):
    """Estimates covariance directly from all published rows at one cutoff."""
    if method == "wls_struct":
        return np.diag([2.0, 1.0, 1.0])
    if len(residuals) < 2:
        return np.eye(3)
    empirical = np.cov(residuals.T)
    diagonal = np.diag(np.diag(empirical))
    if method == "wls_var":
        return diagonal
    if method == "mint_cov":
        return empirical
    if method == "mint":
        return (
            0.9 * empirical + 0.1 * diagonal + 1e-8 * diagonal.max() * np.eye(3)
        )
    if len(residuals) < 3:
        return diagonal
    centered = residuals - residuals.mean(axis=0)
    normalized = centered / np.linalg.norm(centered, axis=0)
    i, j = np.triu_indices(3, 1)
    products = normalized[:, i] * normalized[:, j]
    noise = len(products) * products.var(axis=0, ddof=1).sum()
    intensity = np.clip(noise / np.sum(products.sum(axis=0) ** 2), 0, 1)
    return empirical * (1 - intensity) + diagonal * intensity


@pytest.mark.parametrize("method", _METHODS)
def test_released_batch_solution(run, method):
    """Learns only from complete, strictly earlier vectors for this lead."""
    result = forecast.reconcile(run, _GROUPS, method=method, level=None)
    raw = pd.concat(
        [run.backtest, run.future.assign(available_at=pd.NaT)]
    ).sort_values(_INDEX)
    expected = []
    for _, block in raw.groupby(["model", "horizon"]):
        history = block.loc[block.actual.notna()]
        releases = history.available_at.to_numpy().reshape(-1, 3).max(axis=1)
        errors = (history.actual - history.prediction).to_numpy().reshape(-1, 3)
        for date, rows in block.groupby("origin"):
            points = rows.prediction.to_numpy()
            covariance = _covariance(errors[releases < date], method)
            # Use the bottom-level summing matrix for nonsingular cases.
            if np.linalg.matrix_rank(covariance) == 3:
                weights = _SUMS.T @ np.linalg.inv(covariance)
                projected = _SUMS @ np.linalg.solve(
                    weights @ _SUMS, weights @ points
                )
            else:
                contrast = np.array([1.0, -1.0, -1.0])
                vector = covariance @ contrast
                projected = points - vector * (
                    (contrast @ points) / (contrast @ vector)
                )
            expected.extend(projected)
    actual = pd.concat(
        [result.backtest[_INDEX + ["prediction"]], result.future]
    ).sort_values(_INDEX)
    np.testing.assert_allclose(
        actual.prediction, expected, rtol=1e-9, atol=1e-9
    )


def _draws(frame, count=3):
    """Generates aligned paths with the base predictions as sample means."""
    spread = frame.unique_id.map({"all": 3.0, "east": -1.0, "west": 2.0})
    return pd.concat(
        [
            frame.assign(
                sample=index, prediction=frame.prediction + shift * spread
            )
            for index, shift in enumerate(np.linspace(-1, 1, count))
        ],
        ignore_index=True,
    )


@pytest.mark.parametrize("method", _METHODS)
def test_paths(run, method):
    """Checks each path adds up and its mean agrees with point projections."""
    expected = forecast.reconcile(run, _GROUPS, method=method, level=None)
    history = _draws(run.backtest)
    for frame, target in [
        (history, expected.backtest),
        (_draws(run.future, count=4), expected.future),
    ]:
        prior = None if "actual" in frame or method == "wls_struct" else history
        paths = reconcile_samples(frame, _GROUPS, method=method, history=prior)
        means = paths.groupby(_INDEX).prediction.mean()
        np.testing.assert_allclose(
            means, target.sort_values(_INDEX).prediction, atol=1e-8
        )
        pivot = paths.pivot(
            index=[*_INDEX[:-1], "sample"],
            columns="unique_id",
            values="prediction",
        )
        np.testing.assert_allclose(pivot["all"], pivot.east + pivot.west)


def test_history_errors(run):
    """Rejects missing, duplicated, contradictory or incompatible history."""
    future = _draws(run.future)
    past = _draws(run.backtest)
    with pytest.raises(ValueError, match="Provide history"):
        reconcile_samples(future, _GROUPS, method="mint_shrink")
    for frame, method in [(past, "mint_cov"), (future, "ols")]:
        with pytest.raises(ValueError, match="Specify history"):
            reconcile_samples(frame, _GROUPS, history=past, method=method)
    for history in [
        past[past.model == "north"],
        past[past.horizon == 1],
        past.drop(columns=["actual", "available_at"]),
        past.assign(actual=1.0),
        past.replace({"west": "southwest"}),
    ]:
        with pytest.raises(ValueError, match="earlier history|Incoherent"):
            reconcile_samples(
                future, _GROUPS, history=history, method="wls_var"
            )
    with pytest.raises(ValueError, match="earlier history"):
        reconcile_samples(
            past.drop(columns=["actual", "available_at"]),
            _GROUPS,
            method="mint",
            history=past,
        )


@pytest.mark.parametrize("constant", [False, True])
def test_singular_constraint(run, constant):
    """Falls back to equal adjustments for vanishing contrast variance."""
    past = run.backtest
    errors = past.unique_id.map({"all": 0.0, "east": 1.0, "west": -1.0})
    if not constant:
        errors = errors * past.ds.dt.day
    points = _draws(run.future)
    history = _draws(past.assign(prediction=past.actual + errors))
    actual = reconcile_samples(
        points, _GROUPS, method="mint_cov", history=history
    )
    expected = reconcile_samples(points, _GROUPS)
    np.testing.assert_allclose(
        actual.prediction, expected.prediction, atol=1e-6
    )


def test_nested_counts():
    """The root spans three leaves even though it has two direct children."""
    groups = {"root": ["city", "outer"], "city": ["a", "b"]}
    frame = pd.DataFrame(
        {
            "model": "chain",
            "horizon": 1,
            "sample": 0,
            "origin": pd.Timestamp("2025-04-01"),
            "ds": pd.Timestamp("2025-04-01"),
            "unique_id": ["a", "b", "city", "outer", "root"],
            "prediction": [2.0, 4.0, 7.0, 2.0, 10.0],
        }
    )
    frame = pd.concat([frame, frame.assign(sample=1)], ignore_index=True)
    actual = reconcile_samples(frame, groups, method="wls_struct")
    expected = reconcile_samples(
        frame,
        groups,
        method="wls",
        variances={"root": 3, "city": 2, "a": 1, "b": 1, "outer": 1},
    )
    pd.testing.assert_frame_equal(actual, expected, check_exact=False)


def test_bad_settings(run):
    """Rejects incompatible overrides and out-of-range weights."""
    with pytest.raises(ValueError, match="Expected one of"):
        forecast.reconcile(run, _GROUPS, method=np.array(["mint_shrink"]))
    with pytest.raises(ValueError, match="only for wls"):
        forecast.reconcile(run, _GROUPS, method="wls_var", variances={})
    with pytest.raises(ValueError, match="finite positive"):
        forecast.reconcile(
            run,
            _GROUPS,
            method="wls",
            variances={"all": 10**500, "east": 1, "west": 1},
        )
