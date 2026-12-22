# SPDX-License-Identifier: SUL-1.0
"""Replays publication cutoffs for rolling checkpoint training examples."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _checkpoint_windows
from falak_ml.forecast import panel


def _window():
    dates = pd.date_range("2026-01-01", periods=14).repeat(2)
    data = pd.DataFrame(
        dict(
            unique_id=["z", "a"] * 14,
            ds=dates,
            available_at=dates + pd.Timedelta(1, "D"),
            y=np.arange(len(dates)),
            price=100 + np.arange(len(dates)),
            known_at=dates - pd.Timedelta(2, "D"),
        )
    )
    plan = panel.prepare(data, known=("price",))
    return plan.window(pd.Timestamp("2026-01-11"), 2, include_releases=True)


def test_cutoffs() -> None:
    """Two scored dates and one delay require three feature rows ahead."""
    history, future = _window()
    assert _checkpoint_windows.eligible(history, future, known=True) is None
    # Unsort the rows and preserve the timestamp alignment.
    order = np.random.default_rng(4).permutation(len(history))
    history = history.iloc[order]
    for attr in ("forecast_releases", "forecast_known_at"):
        dates = pd.DatetimeIndex(history.attrs[attr])[order]
        history.attrs[attr] = tuple(dates)
    releases = list(history.attrs["forecast_releases"])
    known = list(history.attrs["forecast_known_at"])
    for index, row in enumerate(history.itertuples()):
        if row.unique_id == "a" and row.ds.day == 2:
            releases[index] = pd.Timestamp("2026-01-05")
        if row.unique_id == "z" and row.ds.day == 7:
            known[index] = pd.Timestamp("2026-01-07")
    history.attrs["forecast_releases"] = tuple(releases)
    history.attrs["forecast_known_at"] = tuple(known)
    mask = _checkpoint_windows.eligible(history, future, known=True)
    np.testing.assert_array_equal(
        mask, [[0, 1, 0, 0, 1, 1, 1], [0, 1, 1, 1, 0, 0, 1]]
    )
    merged = _checkpoint_windows.eligible(
        history, future, known=True, joint=True
    )
    np.testing.assert_array_equal(merged, [[0, 1, 0, 0, 0, 0, 1]])
    targets = _checkpoint_windows.eligible(history, future, known=False)
    assert targets[1, 1:].all()


def test_unavailable() -> None:
    """A feature published at an internal origin cannot feed that example."""
    history, future = _window()
    history.attrs["forecast_known_at"] = (pd.Timestamp("2026-01-10"),) * len(
        history
    )
    with pytest.raises(ValueError, match="No eligible"):
        _checkpoint_windows.eligible(history, future, known=True)
    history.attrs["forecast_known_at"] = (pd.NaT,)
    with pytest.raises(ValueError, match="Invalid"):
        _checkpoint_windows.eligible(history, future, known=True)
    history.attrs.clear()
    with pytest.raises(ValueError, match="known_at"):
        _checkpoint_windows.eligible(history, future, known=True)
    assert _checkpoint_windows.eligible(history, future, known=False) is None


def test_contexts() -> None:
    """Counts back from each cut to the last missing target."""
    gap = np.nan
    targets = np.array(
        [[1.0, 2, 3, gap, 5, 6, 7, 8], [gap, gap, 3, 4, 5, 6, 7, 8]]
    )
    lengths = _checkpoint_windows.contexts(targets, 2, None, False)
    np.testing.assert_array_equal(
        lengths, [[0, 1, 0, 0, 0, 1, 2], [0, 0, 0, 1, 2, 3, 4]]
    )
    joint = _checkpoint_windows.contexts(targets, 2, None, True)
    np.testing.assert_array_equal(joint, [[0, 0, 0, 0, 0, 1, 2]])
    mask = np.ones((2, 7), dtype=bool)
    mask[1, 6] = False
    masked = _checkpoint_windows.contexts(targets, 2, mask, False)
    np.testing.assert_array_equal(masked[:, 6], [2, 0])


def test_groups() -> None:
    """Series within a factor of two share the shortest of their contexts."""
    longest = np.array([90, 500, 60, 30, 1, 14])
    lengths = np.where(np.arange(501) <= longest[:, None], np.arange(501), 0)
    found = _checkpoint_windows.groups(lengths, 100, 2)
    assert [(g.length, g.rows.tolist()) for g in found] == [
        (60, [0, 1, 2]),
        (30, [3]),
        (14, [5]),
    ]
    rng = np.random.default_rng(0)
    rows, starts = found[0].draw(rng, 3000, False)
    # Every series is as likely as another, whatever its length.
    np.testing.assert_allclose(np.bincount(rows) / 3000, 1 / 3, atol=0.03)
    assert starts.min() == 0
    for row in range(3):
        assert starts[rows == row].max() == longest[row] - 60
    assert not _checkpoint_windows.groups(lengths, 1, 2)


def test_same_draws_without_gaps() -> None:
    """A complete panel keeps the windows that a seed drew before."""
    lengths = _checkpoint_windows.contexts(np.ones((5, 40)), 3, None, False)
    group = _checkpoint_windows.groups(lengths, 16, 2)[0]
    assert group.rows.tolist() == [0, 1, 2, 3, 4]
    assert group.length == 16
    rows, starts = group.draw(np.random.default_rng(7), 8, False)
    rng = np.random.default_rng(7)
    np.testing.assert_array_equal(rows, rng.integers(5, size=8))
    np.testing.assert_array_equal(starts, rng.integers(22, size=8))
