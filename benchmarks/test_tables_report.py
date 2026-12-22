# SPDX-License-Identifier: SUL-1.0
"""Checks the summary of the table comparison on made-up results."""

import json

import numpy as np
import pandas as pd
import pytest

from benchmarks import tables_report as report


def _row(tool: str, table: str, loss: float | None, **changes) -> dict:
    """Provides one line of a result file."""
    row = {
        "tool": tool,
        "preset": "best",
        "seconds": 120,
        "table": table,
        "repeat": 0,
        "loss": loss,
        "guess": 1.0,
        "fit_seconds": 100.0,
        "predict_seconds": 2.0,
        "test_rows": 1000,
        "bytes": 3_000_000,
    }
    return row | changes


@pytest.fixture(name="rows")
def _rows(tmp_path):
    """Writes results where ours wins on two tables and theirs fails on one."""
    lines = [
        _row("ours", "a", 0.9),  # Repeated below, as after a crash.
        _row("ours", "a", 0.2),
        _row("theirs", "a", 0.4),
        _row("ours", "b", 0.5, fit_seconds=130.0),
        _row("theirs", "b", 0.45),
        _row("ours", "c", 0.6),
        _row("theirs", "c", None),
        _row("ours", "d", 0.1),
        _row("ours", "a", 0.0, seconds=600),
    ]
    path = tmp_path / "results.jsonl"
    path.write_text("\n".join(map(json.dumps, lines)), encoding="utf-8")
    return report.read([path], 120)


_METHODS = ["ours best", "theirs best"]


def test_failures_count_as_guesses_and_unfinished_splits_are_left_out(rows):
    losses = report.grid(rows, _METHODS)
    assert losses.index.get_level_values("table").tolist() == ["a", "b", "c"]
    np.testing.assert_allclose(losses, [[0.2, 0.4], [0.5, 0.45], [0.6, 1]])


def test_summary_matches_hand_calculations(rows):
    found = report.summary(rows, _METHODS)
    assert found.index.tolist() == _METHODS
    # Guessing scores 0 and the better method 1 on every table.
    ours = np.mean([1, 0.5 / 0.55, 1])
    theirs = np.mean([0.6 / 0.8, 1, 0])
    assert found["score"].tolist() == [round(ours, 3), round(theirs, 3)]
    assert found["best_on"].tolist() == [2, 1]
    assert found["failed"].tolist() == [0, 1]
    assert found["longest"].tolist() == [130, 100]
    assert found["megabytes"].tolist() == [3, 3]
    assert found["rows_per_second"].tolist() == [500, 500]
    assert (found["elo_low"] <= found["elo"]).all()
    assert (found["elo"] <= found["elo_high"]).all()


def test_a_repeated_table_weighs_no_more_than_the_others(rows):
    again = rows[rows["table"] == "b"].assign(repeat=1)
    found = report.summary(pd.concat([rows, again]), _METHODS)
    expected = report.summary(rows, _METHODS)
    assert found["score"].tolist() == expected["score"].tolist()
    assert found["best_on"].tolist() == expected["best_on"].tolist()


def test_duel_lists_our_largest_gains_first(rows):
    duel = report.duels(report.grid(rows, _METHODS), *_METHODS)
    assert duel.index.tolist() == ["a", "c", "b"]
    assert duel["difference_percent"].tolist() == [-50, -40, 11.1]


def test_ratings_follow_the_odds_of_winning():
    # The first method wins 30 of 40 games, with half a win added in total.
    losses = np.array([[0.0, 1.0]] * 30 + [[1.0, 0.0]] * 10)
    first, second = report.elo(losses)
    expected = 400 * np.log10(30.25 / 10.25)
    assert first - second == pytest.approx(expected, abs=0.1)
    assert first + second == pytest.approx(2000)
    equal = report.elo(np.ones((5, 3)))
    np.testing.assert_allclose(equal, 1000)


def test_scores_never_fall_below_a_guess():
    losses = pd.DataFrame({"good": [0.5], "bad": [3.0]})
    found = report.scores(losses, pd.Series([1.0]))
    assert found.to_numpy().tolist() == [[1, 0]]
