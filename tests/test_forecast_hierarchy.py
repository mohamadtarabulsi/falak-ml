# SPDX-License-Identifier: SUL-1.0
"""Checks coherent forecasts, reporting delays and malformed panel inputs."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import hierarchy

_GROUPS = {"all": ["a", "b"]}


def _panel(first: np.ndarray, second: np.ndarray) -> pd.DataFrame:
    """Builds a pair of daily series with a shared calendar."""
    dates = pd.date_range("2025-01-01", periods=len(first))
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], len(dates)),
            "ds": dates.append(dates),
            "y": np.concatenate((first, second)),
        }
    )


@pytest.fixture(scope="module", name="result")
def _result() -> forecast.Run:
    """Backtests two series whose errors cancel at every lead."""
    steps = np.arange(16)
    return forecast.run(
        _panel(steps, 30 - steps),
        {"last": forecast.seasonal(1), "week": forecast.seasonal(7)},
        horizon=2,
        windows=6,
        step=1,
        level=0.5,
    )


def test_recalibrates_totals_without_adding_member_bounds(result):
    """Coherent point sums can be exact even with uncertain components."""
    past = result.backtest.copy()
    future = result.future.copy()
    assert (future.upper > future.lower).all()
    totals = hierarchy.aggregate(result, _GROUPS, level=0.5)
    for rows in (totals.backtest, totals.future):
        assert set(rows.unique_id) == {"all"}
        assert set(rows.model) == {"last", "week", "ensemble", "auto"}
        assert (rows.prediction == 30).all()
        assert not {"n_train", "train_end", "bridge"}.intersection(rows)
        ready = rows.n_calibration > 0
        assert (rows.loc[ready, ["lower", "upper"]] == 30).all().all()
        assert rows.loc[~ready, ["lower", "upper"]].isna().all().all()
    assert (totals.backtest.actual == 30).all()
    assert not {"actual", "available_at"}.intersection(totals.future)
    assert (totals.leaderboard.n == 12).all()
    assert (totals.leaderboard.n_intervals == 9).all()
    assert (totals.leaderboard.mae == 0).all()
    assert (totals.leaderboard.coverage == 1).all()
    pd.testing.assert_frame_equal(result.backtest, past)
    pd.testing.assert_frame_equal(result.future, future)


def test_multiple_groups_overlapping_origins_and_shuffled_rows(result):
    """Matches an independent sum for every historical and live row."""
    shuffled = dataclasses.replace(
        result,
        backtest=result.backtest.sample(frac=1, random_state=10),
        future=result.future.sample(frac=1, random_state=6),
    )
    groups = {"both": ("a", "b"), "first": ["a"], "second": ["b"]}
    totals = hierarchy.aggregate(shuffled, groups, level=None)
    keys = ["origin", "horizon", "ds", "model"]
    for source, target in (
        (result.backtest, totals.backtest),
        (result.future, totals.future),
    ):
        assert not {"lower", "upper", "n_calibration"}.intersection(target)
        for name, ids in groups.items():
            members = source[source.unique_id.isin(ids)]
            expected = members.groupby(keys).prediction.sum()
            subset = target[target.unique_id == name]
            actual = subset.set_index(keys).prediction.sort_index()
            pd.testing.assert_series_equal(actual, expected)
    board = totals.leaderboard
    assert (board.n == 36).all()
    assert board.mae.is_monotonic_increasing
    assert board.set_index("model").loc["last", "mae"] == 1


def test_auto_preserves_mixed_member_choices():
    """Uses the best forecaster per series and preserves cold-start ties."""
    steps = np.arange(16)
    result = forecast.run(
        _panel(steps, 10 * (steps % 2)),
        {"last": forecast.seasonal(1), "pair": forecast.seasonal(2)},
        horizon=1,
        windows=5,
        ensemble=False,
    )
    totals = hierarchy.aggregate(result, _GROUPS)
    past = totals.backtest[totals.backtest.model == "auto"]
    assert past.selected_model.iloc[0] == "last"
    assert past.selected_model.iloc[1:].isna().all()
    live = totals.future.set_index("model")
    assert pd.isna(live.loc["auto", "selected_model"])
    assert live.loc["auto", "prediction"] == 15
    assert live.loc["last", "prediction"] == 25
    assert live.loc["pair", "prediction"] == 14
    assert live.lower.isna().all()


def test_group_waits_for_last_release_and_windows_by_publication():
    """A late large loss enters only after both actuals have arrived."""
    data = _panel(np.arange(10), np.arange(10))
    result = forecast.run(
        data,
        {"last": forecast.seasonal(1)},
        horizon=1,
        windows=4,
        ensemble=False,
        select=False,
    )
    past = result.backtest.copy()
    dates = past.origin.drop_duplicates().sort_values().to_list()
    delay = (past.unique_id == "b") & (past.origin == dates[0])
    past.loc[delay, "available_at"] = dates[2]
    past.loc[delay, "prediction"] -= 100
    # The last actual arrives exactly at the live origin.
    end = (past.unique_id == "a") & (past.origin == dates[3])
    past.loc[end, "available_at"] = result.future.origin.iloc[0]
    updated = dataclasses.replace(result, backtest=past)
    totals = hierarchy.aggregate(updated, _GROUPS, level=0.5)
    assert "selected_model" not in totals.backtest
    assert totals.backtest.available_at.iloc[0] == dates[2]
    assert totals.backtest.n_calibration.to_list() == [0, 0, 1, 3]
    assert totals.future.n_calibration.item() == 3
    bounded = hierarchy.aggregate(
        updated, _GROUPS, level=0.6, calibration_window=2
    )
    assert bounded.future.n_calibration.item() == 2
    assert bounded.future.upper.item() - bounded.future.prediction.item() == 102


@pytest.mark.parametrize(
    "groups",
    [
        {},
        ["a", "b"],
        {"": ["a"]},
        {" x": ["a"]},
        {"\na": ["a"]},
        {1: ["a"]},
        {"a": ["b"]},
        {"total": []},
        {"total": "a"},
        {"total": {"a", "b"}},
        {"total": ["a", "a"]},
        {"total": ["c"]},
        {"total": [1]},
        {"east": ["a"], "total": ["east", "b"]},
    ],
)
def test_rejects_invalid_membership(result, groups):
    with pytest.raises(ValueError):
        hierarchy.aggregate(result, groups)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: f.iloc[0:0], "nonempty"),
        (lambda f: f.iloc[1:], "incomplete"),
        (lambda f: pd.concat([f, f]), "Duplicate"),
        (lambda f: f.assign(prediction=np.inf), "finite"),
        (lambda f: f.assign(prediction=1e308), "numeric range"),
        (lambda f: f.assign(selected_model="unknown"), "selected_model"),
        (lambda f: f[f.model != "week"], "model"),
        (lambda f: f[f.unique_id == "a"], "unique_id"),
        (lambda f: f[f.horizon == 1], "horizon"),
        (lambda f: f.assign(ds=f.origin), "target dates"),
        (lambda f: f.assign(origin=f.origin - pd.Timedelta(1, "D")), "dates"),
        (lambda f: f.assign(actual=np.arange(len(f))), "Inconsistent actual"),
        (lambda f: f.assign(available_at=f.origin), "precedes ds"),
    ],
)
def test_rejects_broken_history(result, change, message):
    broken = dataclasses.replace(result, backtest=change(result.backtest))
    with pytest.raises(ValueError, match=message):
        hierarchy.aggregate(broken, _GROUPS)


def test_checks_live_rows_even_without_intervals(result):
    earlier = result.future.copy()
    earlier[["origin", "ds"]] -= pd.Timedelta(2, "D")
    with pytest.raises(ValueError, match="future origin"):
        hierarchy.aggregate(
            dataclasses.replace(result, future=earlier), _GROUPS, level=None
        )
    with pytest.raises(ValueError, match="finite"):
        hierarchy.aggregate(
            dataclasses.replace(
                result, future=result.future.assign(prediction=np.inf)
            ),
            _GROUPS,
            level=None,
        )


def test_rejects_invalid_settings(result):
    with pytest.raises(ValueError, match="Run"):
        hierarchy.aggregate(result.backtest, _GROUPS)
    with pytest.raises(ValueError, match="requires a level"):
        hierarchy.aggregate(result, _GROUPS, level=None, calibration_window=3)
    with pytest.raises(ValueError, match="level"):
        hierarchy.aggregate(result, _GROUPS, level=1.0)
    with pytest.raises(ValueError, match="window"):
        hierarchy.aggregate(result, _GROUPS, calibration_window=0)
