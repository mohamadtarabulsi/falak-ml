# SPDX-License-Identifier: SUL-1.0
"""Compare hierarchical projections against analytic and matrix solutions."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_GROUPS = {"sum": ["a", "b"]}
_VARIANCES = {"a": 1.0, "b": 3.0, "sum": 2.0}


def _run(nested=False, horizon=1):
    """Builds a panel whose totals are estimated separately."""
    steps = np.arange(30)
    values = {"a": steps, "b": steps % 4}
    values["sum"] = values["a"] + values["b"]
    if nested:
        values["c"] = steps**2
        values["root"] = values["sum"] + values["c"]
    rows = pd.concat(
        [
            pd.DataFrame(
                {
                    "ds": pd.date_range("2024-01-01", periods=len(steps)),
                    "unique_id": name,
                    "y": series,
                }
            )
            for name, series in values.items()
        ],
        ignore_index=True,
    )
    return forecast.run(
        rows,
        {"base": forecast.model("naive")},
        horizon=horizon,
        windows=10,
        level=None,
        step=1,
        ensemble=False,
        select=False,
        direction=True,
    )


@pytest.fixture(scope="module", name="result")
def _result():
    """Fixes the discrepancies so each constraint is violated by three."""
    result = _run()
    points = {"a": 2.0, "b": 4.0, "sum": 9.0}
    for frame in (result.backtest, result.future):
        frame["prediction"] = frame["unique_id"].map(points)
    return result


@pytest.mark.parametrize(
    "settings, expected",
    [
        ({}, [3, 5, 8]),
        (dict(method="wls", variances=_VARIANCES), [2.5, 5.5, 8]),
    ],
)
def test_projection(result, settings, expected):
    """Higher variance allows a larger correction to the same base point."""
    original = result.future.copy()
    adjusted = forecast.reconcile(result, _GROUPS, level=0.5, **settings)
    for frame in (adjusted.backtest, adjusted.future):
        table = frame.pivot(
            index="origin", columns="unique_id", values="prediction"
        )
        np.testing.assert_allclose(table, np.tile(expected, (len(table), 1)))
    assert "direction_accuracy" in adjusted.leaderboard
    assert adjusted.future["lower"].notna().all()
    pd.testing.assert_frame_equal(result.future, original)


@pytest.mark.parametrize("method", ["ols", "mint"])
def test_nested(method):
    """Align arbitrary row order and handle compound constraints."""
    run = _run(nested=True, horizon=3)
    groups = {"root": ["sum", "c"], **_GROUPS}
    for frame in (run.backtest, run.future):
        frame.loc[frame["unique_id"] == "root", "prediction"] += 8
        frame.loc[frame["unique_id"] == "a", "prediction"] -= 2
    run = dataclasses.replace(
        run, backtest=run.backtest.sample(frac=1, random_state=1)
    )
    adjusted = forecast.reconcile(run, groups, method=method, level=None)
    for frame in (adjusted.backtest, adjusted.future):
        table = frame.pivot(
            index=["origin", "horizon"],
            columns="unique_id",
            values="prediction",
        )
        np.testing.assert_allclose(table["sum"], table["a"] + table["b"])
        np.testing.assert_allclose(table["root"], table["sum"] + table["c"])
        assert "lower" not in frame


def test_released_covariance(result):
    """Compare with a batch solve over complete strictly released vectors."""
    past = result.backtest.copy()
    origin = result.future.origin.iloc[0]
    last = past.ds.max()
    past.loc[(past.ds == last) & (past.unique_id == "a"), "available_at"] = (
        origin
    )
    past.loc[(past.ds == last) & (past.unique_id != "b"), "actual"] += 100
    run = dataclasses.replace(result, backtest=past)
    forecasted = forecast.reconcile(run, _GROUPS, method="mint", level=None)
    errors = (past.actual - past.prediction).rename("error")
    errors = past.assign(error=errors).pivot(
        index="origin", columns="unique_id", values="error"
    )
    sums = np.array([[1, 0], [0, 1], [1, 1]])
    points = np.array([2, 4, 9])
    for frame in (forecasted.backtest, forecasted.future):
        for date, group in frame.groupby("origin"):
            released = errors.loc[
                (errors.index < date) & (errors.index != last)
            ]
            covariance = np.eye(3)
            if len(released) >= 2:
                empirical = np.cov(released.T)
                covariance = 0.9 * empirical + 0.1 * np.diag(np.diag(empirical))
                covariance += 1e-8 * np.max(empirical) * np.eye(3)
            weights = sums.T @ np.linalg.inv(covariance)
            expected = sums @ np.linalg.solve(weights @ sums, weights @ points)
            np.testing.assert_allclose(
                group.sort_values("unique_id").prediction, expected, atol=1e-6
            )


@pytest.mark.parametrize(
    "settings",
    [
        dict(method="bad"),
        dict(method="wls"),
        dict(variances=_VARIANCES),
        dict(method="wls", variances=[1, 2, 3]),
        dict(method="wls", variances={"a": 1, "b": 2}),
        *(
            dict(method="wls", variances=dict(_VARIANCES, a=bad))
            for bad in [0, np.nan, -1, np.inf, True, 1e-20]
        ),
    ],
)
def test_invalid_settings(result, settings):
    """Fail before evaluating ill-defined projections."""
    with pytest.raises(ValueError):
        forecast.reconcile(result, _GROUPS, **settings)


@pytest.mark.parametrize(
    "groups",
    [
        None,
        {},
        {"west": ["a"]},
        {"sum": ["a", "a"]},
        {"sum": "ab"},
        {"sum": ["c"]},
        {"sum": ["a", "sum"]},
        {"sum": ["a", "b"], "b": ["a"]},
    ],
)
def test_invalid_constraints(result, groups):
    """Reject cycles, unknown nodes and double counting."""
    with pytest.raises(ValueError):
        forecast.reconcile(result, groups)


@pytest.mark.parametrize("field", ["reference", "actual"])
def test_observations(result, field):
    """The projection cannot repair inconsistent observed totals."""
    past = result.backtest.copy()
    past.loc[past.unique_id == "a", field] += 1
    with pytest.raises(ValueError, match=field):
        forecast.reconcile(dataclasses.replace(result, backtest=past), _GROUPS)


def test_selection():
    """A constant error series and a selected model preserve all sums."""
    result = forecast.run(
        pd.DataFrame(
            {
                "ds": list(pd.date_range("2020", periods=35)) * 3,
                "unique_id": np.repeat(["a", "b", "sum"], 35),
                "y": np.concatenate(
                    [np.arange(35), np.ones(35), np.arange(1, 36)]
                ),
            }
        ),
        {
            "naive": forecast.model("naive"),
            "mean": forecast.model("mean"),
        },
        horizon=2,
        windows=8,
        direction=True,
    )
    adjusted = forecast.reconcile(result, _GROUPS, method="mint")
    assert set(adjusted.future.model) == set(result.future.model)
    for frame in (adjusted.backtest, adjusted.future):
        assert "selected_model" not in frame
        table = frame.pivot(
            index=["model", "horizon", "ds"],
            columns="unique_id",
            values="prediction",
        )
        np.testing.assert_allclose(table["sum"], table["a"] + table["b"])
