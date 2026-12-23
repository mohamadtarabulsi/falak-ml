# SPDX-License-Identifier: SUL-1.0
"""Tests the chance to end above a level against known answers."""

import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml import __main__
from falak_ml import markets
from falak_ml._commands import _questions

_STEP = 0.001


def _walk(seed: int = 0, count: int = 3000, drift: float = 0.0):
    """Makes minutes with equally rough steps."""
    rng = np.random.default_rng(seed)
    level = 100 * np.exp(np.cumsum(rng.normal(drift, _STEP, count)))
    return pd.DataFrame(
        {
            "time": pd.date_range("2026-01-01", periods=count, freq="min"),
            "price": level,
        }
    )


def test_a_random_walk_has_the_textbook_chance():
    """Ending above is a normal tail, and touching is twice that."""
    ahead, wide = 25, _STEP * 5
    found, touched = [], []
    for seed in range(5):
        data = _walk(seed)
        last = data["price"].iloc[-1]
        levels = last * np.exp(wide * np.array([-1.0, 0.0, 0.5, 1.5]))
        table = markets.level_chance(data, levels, ahead=ahead).levels
        found.append(table["above"])
        touched.append(table["touched"])
        assert (table["chance"] > 0.001).all()
    expected = stats.norm.sf([-1.0, 0.0, 0.5, 1.5])
    assert np.mean(found, axis=0) == pytest.approx(expected, abs=0.02)
    # Steps end between two looks, which moves the barrier by 0.58 steps.
    away = np.array([1.0, 0.5, 1.5]) + 0.5826 / 5
    assert np.mean(touched, axis=0)[[0, 2, 3]] == pytest.approx(
        2 * stats.norm.sf(away), abs=0.03
    )


def test_a_price_that_always_rises_fails_the_test():
    """The assumption that it may as well fall is checked on the past."""
    data = _walk(count=4000, drift=0.4 * _STEP)
    last = data["price"].iloc[-1]
    found = markets.level_chance(data, [last], ahead=20, quotes=[0.55])
    row = found.levels.iloc[0]
    assert row["said"] == pytest.approx(0.5, abs=0.03)
    assert row["happened"] > 0.85
    assert "doesn't fit" in found.report()
    # No looks cheap, but the miss of the past is larger.
    assert row["error"] > row["no_gain"] > 0
    assert "may be wrong" in found.report()


def test_the_worth_of_a_contract_is_worked_out_by_hand():
    """Cents are read as shares, and both sides pay the fee."""
    data = _walk()
    last = data["price"].iloc[-1]
    found = markets.level_chance(
        data, [last * 0.5, last * 2], ahead=5, quotes=[60, 0.4], fee=0.1
    )
    assert found.levels["above"].tolist() == [1, 0]
    assert found.levels["yes_gain"].tolist() == pytest.approx([0.376, -0.424])
    assert found.levels["no_gain"].tolist() == pytest.approx([-0.424, 0.376])
    assert "yes is worth 37.6 cents more than it costs" in found.report()


def test_earlier_times_do_not_overlap_and_do_not_look_ahead():
    """A change of the last steps leaves the earlier answers alone."""
    data = _walk(count=1000)
    level = [float(data["price"].iloc[-1]) * 1.001]
    before = markets.level_chance(data, level, ahead=30).replay
    gaps = before["moment"].diff().dropna().unique()
    assert gaps.tolist() == [pd.Timedelta(30, "min")]
    assert len(before) == (999 - 250) // 30
    assert before["moment"].iloc[-1] == data["time"].iloc[-31]


def test_the_end_can_be_a_time():
    """A date is turned into the rows of the table until then."""
    data = _walk()
    level = [100.0]
    found = markets.level_chance(data, level, until="2026-01-03 03:00")
    assert found.ahead == 61 and "61 steps later" in found.report()
    with pytest.raises(ValueError, match="after 2026"):
        markets.level_chance(data, level, until="2025-01-01")
    with pytest.raises(ValueError, match="after 2026"):
        markets.level_chance(data, level, until="2026-02-01", ahead=3)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"levels": []}, "above zero"),
        ({"levels": [-5]}, "above zero"),
        ({"quotes": [1, 2]}, "one price per level"),
        ({"quotes": [100]}, "between 0 and 1"),
        ({"ahead": 0}, "from 1 on"),
    ],
)
def test_wrong_requests_are_explained(change, message):
    """Each error says what is needed."""
    with pytest.raises(ValueError, match=message):
        markets.level_chance(_walk(count=400), **{"levels": [100], **change})


def test_a_table_with_several_prices_is_refused():
    """Nobody can tell whose level it is."""
    data = pd.concat([_walk().assign(symbol=name) for name in "AB"])
    with pytest.raises(ValueError, match="holds 2 prices"):
        markets.level_chance(data, [100])


def test_the_menu_and_the_command(tmp_path, monkeypatch, capsys):
    """The menu offers it for prices, and the command saves its tables."""
    path = tmp_path / "coin.csv"
    data = _walk(count=600).rename(columns={"price": "close"})
    data.to_csv(path, index=False)
    commands = [q.command[0] for q in _questions.overview(path).questions]
    assert commands[:3] == ["auto", "price-risk", "level-chance"]
    words = ["falak-ml", "level-chance", str(path), "--level", "99", "101"]
    words += ["--ahead", "15", "--quote", "50", "40", "--fee", "0.07"]
    monkeypatch.setattr(sys, "argv", words)
    __main__.main()
    assert "15 steps later" in capsys.readouterr().out
    folder = tmp_path / "coin-level-chance"
    assert pd.read_csv(folder / "levels.csv")["level"].tolist() == [99, 101]
    assert len(pd.read_csv(folder / "replay.csv")) == 2 * 23
