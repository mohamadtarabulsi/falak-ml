# SPDX-License-Identifier: SUL-1.0
"""Exercise capacity-aware reconciliation across origins, leads and draws."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_GROUPS = {"all": ["a", "b"]}


@pytest.fixture(scope="module", name="run")
def _run():
    """Trains two models on store and chain sales with overlapping forecasts."""
    index = np.arange(35)
    wide = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=len(index)),
            "a": index % 5 + 10,
            "b": index % 9 + 15,
        }
    )
    wide["all"] = wide.a + wide.b
    panel = wide.melt(id_vars="ds", var_name="unique_id", value_name="y")
    return forecast.run(
        panel,
        {"last": forecast.seasonal(1), "week": forecast.seasonal(7)},
        horizon=2,
        windows=8,
        step=1,
        level=0.5,
        direction=True,
        ensemble=False,
        select=False,
    )


def _draws(values, ids=("a", "b", "all")):
    """Builds a complete joint sample for a single date."""
    return pd.DataFrame(
        {
            "model": "test",
            "unique_id": np.repeat(ids, len(values)),
            "sample": np.tile(np.arange(len(values)), len(ids)),
            "ds": pd.Timestamp("2025-01-01"),
            "origin": pd.Timestamp("2025-01-01"),
            "horizon": 1,
            "prediction": np.array(values).T.ravel(),
        }
    )


def _wide(frame, ids=("a", "b", "all")):
    """Shows one row per joint draw for checking the projection."""
    table = frame.pivot(
        index=["model", "origin", "horizon", "sample"],
        columns="unique_id",
        values="prediction",
    )
    return table[list(ids)].to_numpy()


def test_projects_instead_of_clipping():
    """On the a=0 face, b and the total must share their mean."""
    base = _draws([[-4, 8, 10], [3, 2, 5], [2, 1, -20], [-1, -1, 5]])
    base["unique_id"] = pd.Categorical(
        base.unique_id, categories=["b", "all", "a"], ordered=True
    )
    result = forecast.reconcile_bounded_samples(
        base.sample(frac=1, random_state=11), _GROUPS
    )
    np.testing.assert_allclose(
        _wide(result),
        [[0, 9, 9], [3, 2, 5], [0, 0, 0], [4 / 3, 4 / 3, 8 / 3]],
        atol=1e-12,
    )


def test_fixed_total_allocates_changes_by_variance():
    """Fixing the sum leaves a one-dimensional weighted minimization."""
    base = _draws([[3, 2, 5], [1, 10, 11]])
    result = forecast.reconcile_bounded_samples(
        base,
        _GROUPS,
        bounds={"all": (9, 9)},
        variances={"a": 1, "b": 3, "all": 100},
    )
    np.testing.assert_allclose(_wide(result), [[4, 5, 9], [0.5, 8.5, 9]])


def test_overlap_and_nested_sums():
    """Two crossing totals and a nested total can pin every leaf."""
    ids = ("a", "b", "c", "ab", "bc", "all")
    groups = {"ab": ["b", "a"], "all": ["ab", "c"], "bc": ["b", "c"]}
    base = _draws([[9, 8, 3, 23, 64, 15], [8, -50, 4, -10, 6, 7]], ids)
    result = forecast.reconcile_bounded_samples(
        base,
        groups,
        bounds={"ab": (6, 6), "bc": (5, 5), "all": (9, 9)},
    )
    np.testing.assert_allclose(_wide(result, ids), [[4, 2, 3, 6, 5, 9]] * 2)


def test_known_optima():
    """Constructs problems with independent optimality certificates."""
    rng = np.random.default_rng(31)
    ids = ("a", "b", "c", "ab", "bc")
    groups = {"ab": ["b", "a"], "bc": ["b", "c"]}
    summing = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1]])
    constraints = np.array([[-1, -1, 0, 1, 0], [0, -1, -1, 0, 1]])
    for _ in range(25):
        expected = summing @ rng.uniform(1, 20, size=3)
        variance = 10 ** rng.uniform(-3, 3, size=5)
        # Gradient at the solution is a sum of a normal to the equality
        # space and inward normals at the two active inequality faces.
        offset = constraints.T @ rng.normal(size=2)
        offset[1] -= rng.uniform(1, 8)
        offset[3] += rng.uniform(1, 8)
        predictions = expected + variance * offset
        result = forecast.reconcile_bounded_samples(
            _draws([predictions], ids),
            groups,
            bounds={"b": (expected[1], None), "ab": (None, expected[3])},
            variances=dict(zip(ids, variance)),
        )
        np.testing.assert_allclose(_wide(result, ids)[0], expected, atol=1e-9)


def test_run_scoring_and_calibration(run):
    """Scores adjusted predictions and rebuilds intervals from their errors."""
    original = run.backtest.copy()
    result = forecast.reconcile_bounded(
        run, _GROUPS, bounds={"a": (None, 6)}, level=0.5, calibration_window=4
    )
    pd.testing.assert_frame_equal(original, run.backtest)
    for frame, base in (
        (result.backtest, original),
        (result.future, run.future),
    ):
        np.testing.assert_allclose(frame.base_prediction, base.prediction)
        np.testing.assert_allclose(
            frame.base_prediction + frame.adjustment, frame.prediction
        )
        stores = frame[frame.unique_id == "a"]
        assert (stores.prediction == 6).all() and stores.at_upper.all()
        assert not frame.at_lower.any()
        totals = frame.pivot(
            index=["model", "origin", "horizon"],
            columns="unique_id",
            values="prediction",
        )
        np.testing.assert_allclose(totals["all"], totals.a + totals.b)
    assert result.future.n_calibration.eq(4).all()
    assert result.backtest.n_calibration.min() == 0
    board = result.leaderboard.set_index("model")
    for model, group in result.backtest.groupby("model"):
        mae = (group.actual - group.prediction).abs().mean()
        assert board.loc[model, "mae"] == pytest.approx(mae)
    assert "direction_accuracy" in board
    assert not result.future.lower.equals(run.future.lower)


def test_no_limits_matches_unconstrained_reconciliation(run):
    """Compare with the independent linear projection on signed predictions."""
    variances = {"a": 1.0, "b": 3.0, "all": 4.0}
    live = run.future.copy()
    live.loc[live.unique_id == "a", "prediction"] = -80
    mixed = dataclasses.replace(run, future=live.sample(frac=1, random_state=2))
    plain = forecast.reconcile(
        mixed, _GROUPS, method="wls", variances=variances, level=None
    )
    bounded = forecast.reconcile_bounded(
        mixed, _GROUPS, nonnegative=False, variances=variances, level=None
    )
    assert bounded.future.bound_lower.isna().all()
    assert bounded.future.prediction.min() < 0
    assert "lower" not in bounded.future
    np.testing.assert_allclose(
        plain.future.prediction, bounded.future.prediction
    )


def test_revision_at_origin_waits_for_next_issue(run):
    """A future revision cannot leak into either overlapping backtest."""
    ds = run.backtest.ds.sort_values().unique()[2]
    schedule = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": ds,
            "known_at": [
                ds,
                ds - pd.Timedelta(days=1),
                ds - pd.Timedelta(days=2),
            ],
            "upper": [0, 3, 4],
        }
    )
    schedule["known_at"] = schedule.known_at.dt.tz_localize(
        "UTC"
    ).dt.tz_convert("US/Pacific")
    past = forecast.reconcile_bounded(run, _GROUPS, schedule=schedule).backtest
    target = past[(past.ds == ds) & (past.unique_id == "a")]
    assert len(target) == 4
    np.testing.assert_array_equal(target.prediction, 2 + target.horizon)
    assert past.loc[past.ds != ds, "bound_upper"].isna().all()
    schedule.loc[0, "upper"] = 600
    changed = forecast.reconcile_bounded(run, _GROUPS, schedule=schedule)
    pd.testing.assert_frame_equal(past, changed.backtest)


def test_scenario_workflow_replaces_limits_without_widening_defaults(run):
    """All samples obey the latest dates, with an open endpoint on revision."""
    ds = run.future.ds.min()
    schedule = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": ds,
            "known_at": [ds - pd.Timedelta(days=i) for i in (2, 1)],
            "upper": [4, None],
            "lower": [None, 6],
        }
    )
    paths = pd.concat(
        [
            forecast.paths(run, model=name, num_samples=15)
            for name in ("last", "week")
        ]
    )
    result = forecast.reconcile_bounded_samples(
        paths, _GROUPS, bounds={"a": (None, 7)}, schedule=schedule
    )
    assert len(result) == len(paths)
    values = _wide(result)
    np.testing.assert_allclose(values[:, 2], values[:, :2].sum(axis=1))
    assert (values[:, 0] <= 7).all()
    assert (
        result.loc[
            (result.ds == ds) & (result.unique_id == "a"), "prediction"
        ].min()
        >= 6
    )


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"nonnegative": 1}, "boolean"),
        ({"bounds": {"x": (1, 2)}}, "known"),
        ({"bounds": {"a": (1,)}}, "lower and upper"),
        ({"bounds": {"a": (True, 2)}}, "finite"),
        ({"bounds": {"a": (None, np.inf)}}, "finite"),
        ({"bounds": {"a": (1, 0)}}, "Infeasible"),
        ({"bounds": {"a": (None, -1)}}, "Infeasible"),
        ({"bounds": {"a": (5, None), "all": (None, 4)}}, "Infeasible.*origin"),
        ({"variances": {"a": 1}}, "every series"),
    ],
)
def test_bad_limits(kwargs, match):
    """Rejects impossible systems even when each range is valid alone."""
    with pytest.raises(ValueError, match=match):
        forecast.reconcile_bounded_samples(
            _draws([[1, 2, 3]]), _GROUPS, **kwargs
        )


@pytest.mark.parametrize(
    "change,match",
    [
        ({"unique_id": "unknown"}, "Unknown"),
        ({"known_at": "bad date"}, "ISO"),
        ({"lower": 4}, "exceeds"),
        ({"known_at": "2024-12-30"}, "Duplicate"),
        ({"upper": "2"}, "finite"),
    ],
)
def test_bad_revisions(change, match):
    """Rejects ambiguous, malformed and contradictory published revisions."""
    schedule = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": "2025-01-01",
            "known_at": ["2024-12-29", "2024-12-30"],
            "upper": 3,
        }
    )
    with pytest.raises(ValueError, match=match):
        forecast.reconcile_bounded_samples(
            _draws([[1, 2, 3]]), _GROUPS, schedule=schedule.assign(**change)
        )


def test_requires_full_grid_and_coherent_observations(run):
    """Never silently replaces outcomes or fills in missing samples."""
    bad = run.backtest.assign(actual=1.0)
    with pytest.raises(ValueError, match="actual"):
        forecast.reconcile_bounded(
            dataclasses.replace(run, backtest=bad), _GROUPS
        )
    with pytest.raises(ValueError, match="limits|known_at"):
        forecast.reconcile_bounded(run, _GROUPS, schedule=pd.DataFrame())
    with pytest.raises(ValueError, match="labels"):
        forecast.reconcile_bounded_samples(
            _draws([[1, 2, 3], [2, 3, 5]])[1:], _GROUPS
        )
