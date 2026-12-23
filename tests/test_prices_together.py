# SPDX-License-Identifier: SUL-1.0
"""Tests that pairs of prices are found if they exist, and not otherwise."""

import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import __main__
from falak_ml import markets
from falak_ml._commands import _questions
from falak_ml.markets import _gaps


def _table(seed: int, pair: bool = False, count: int = 1000) -> pd.DataFrame:
    """Makes six prices with a common force. BBB may follow AAA."""
    rng = np.random.default_rng(seed)
    force = rng.normal(0, 0.005, count)
    logs = np.cumsum(force + rng.standard_t(5, (6, count)) * 0.01, axis=1)
    if pair:
        gap = np.zeros(count)
        for day in range(1, count):
            gap[day] = 0.93 * gap[day - 1] + rng.normal(0, 0.01)
        logs[1] = 0.8 * logs[0] + gap
    names = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    data = pd.DataFrame(100 * np.exp(logs.T), columns=names)
    data.insert(0, "Date", pd.bdate_range("2020-01-01", periods=count))
    return data


def _named(table: pd.DataFrame) -> list[set]:
    held = table[table["holds"]]
    return [set(pair) for pair in zip(held["first"], held["second"])]


def test_real_pairs_are_found_with_their_speed():
    """Most pairs are found, and gaps halve as fast as they were made to."""
    found, speeds = 0, []
    for seed in range(12):
        prices = _table(seed, pair=True).drop(columns="Date")
        table = _gaps.find(prices)
        found += {"AAA", "BBB"} in _named(table)
        both = table["first"].isin(["AAA", "BBB"])
        both &= table["second"].isin(["AAA", "BBB"])
        speeds.append(table.loc[both, "half_life"].iloc[0])
    assert found >= 8
    truth = np.log(0.5) / np.log(0.93)
    assert np.median(speeds) == pytest.approx(truth, rel=0.35)


def test_prices_without_a_relation_give_few_pairs():
    """Fifteen pairs per table are tested, and hardly any table names one."""
    wrong = sum(
        bool(_named(_gaps.find(_table(seed).drop(columns="Date"))))
        for seed in range(40)
    )
    assert wrong <= 5


def test_the_test_value_is_the_published_one():
    """Luck passes the lines of Dickey and Fuller as often as they say."""
    early, later = _gaps._luck()  # pylint: disable=protected-access
    # MacKinnon (2010) for 240 steps and two prices, and for one series.
    assert np.quantile(early, 0.05) == pytest.approx(-3.36, abs=0.06)
    assert np.quantile(later, 0.05) == pytest.approx(-2.88, abs=0.06)


def test_a_long_table_gives_the_same_as_a_wide_one():
    """A name and a price per row, in any order, is the same table."""
    wide = _table(0, pair=True)
    long = wide.melt("Date", var_name="Ticker", value_name="Close")
    one = markets.prices_together(wide)
    two = markets.prices_together(long.sample(frac=1, random_state=0))
    assert one.report() == two.report()
    pd.testing.assert_frame_equal(one.pairs, two.pairs)


def test_the_common_force_and_odd_days():
    """Prices that start to move as one, and one day that breaks the rule."""
    rng = np.random.default_rng(0)
    alone = rng.normal(0, 0.01, (600, 4))
    alone[500:] = 0.2 * alone[500:] + rng.normal(0, 0.01, (100, 1))
    data = pd.DataFrame(
        100 * np.exp(alone.cumsum(axis=0)), columns=list("WXYZ")
    )
    data.insert(0, "date", pd.date_range("2024-01-01", periods=600))
    found = markets.prices_together(data)
    share = found.days["common"]
    assert share[100:480].max() < 0.5 and share.iloc[-1] > 0.9
    # Small opposite moves are odd once all move as one.
    alone = np.repeat(rng.normal(0, 0.01, (600, 1)), 3, axis=1)
    alone += rng.normal(0, 0.001, alone.shape)
    alone[-1] = [0.01, -0.01, 0.01]
    odd = pd.DataFrame(100 * np.exp(alone.cumsum(axis=0)), columns=list("XYZ"))
    odd.insert(0, "date", data["date"])
    found = markets.prices_together(odd)
    assert found.days["oddness"].idxmax() == 598
    assert "fit together badly" in found.report()
    assert found.likeness.loc["X", "Y"] > 0.95


def test_prices_that_lack_days_are_left_out():
    """A price that began late is named, and too few prices are an error."""
    data = _table(0)
    data.loc[:500, "CCC"] = np.nan
    found = markets.prices_together(data)
    assert "CCC" not in found.prices
    assert "left out, such as CCC" in found.report()
    one = data[["Date", "AAA"]].set_axis(["Date", "Close"], axis=1)
    with pytest.raises(ValueError, match="at least two prices"):
        markets.prices_together(one)
    with pytest.raises(ValueError, match="share at least 300"):
        markets.prices_together(data[:200])


def test_the_menu_and_the_command(tmp_path, monkeypatch, capsys):
    """Tickers side by side lead to the comparison."""
    path = tmp_path / "data.csv"
    _table(0, pair=True).to_csv(path, index=False)
    commands = [q.command[0] for q in _questions.overview(path).questions]
    assert "together" in commands[:3]
    # Short names in capitals can be anything.
    rng = np.random.default_rng(0)
    sales = pd.DataFrame(
        rng.poisson(50, (400, 2)) + 1, columns=["SHOES", "HATS"]
    )
    sales.insert(0, "DATE", pd.date_range("2025-01-01", periods=400))
    sales.to_csv(tmp_path / "sales.csv", index=False)
    found = _questions.overview(tmp_path / "sales.csv").questions
    assert "together" not in [question.command[0] for question in found]
    monkeypatch.setattr(sys, "argv", ["falak-ml", "together", str(path)])
    __main__.main()
    assert "15 pairs were tested" in capsys.readouterr().out
    folder = tmp_path / "data-together"
    assert len(pd.read_csv(folder / "pairs.csv")) == 15
    assert len(pd.read_csv(folder / "likeness.csv")) == 6
