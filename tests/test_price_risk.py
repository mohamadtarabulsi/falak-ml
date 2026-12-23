# SPDX-License-Identifier: SUL-1.0
"""Tests that the risk of a price is the one it was made with."""

import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import __main__
from falak_ml import markets
from falak_ml._commands import _questions
from falak_ml.markets import _phases
from falak_ml.markets import _risk_tests
from falak_ml.markets import _rough_days

_SHOCK, _FALL, _MEMORY, _USUAL = 0.05, 0.1, 0.85, 0.012**2


def _next(rough, move):
    """Returns the variance after a move."""
    level = _USUAL * (1 - _SHOCK - _FALL / 2 - _MEMORY)
    return level + (_SHOCK + _FALL * (move < 0)) * move**2 + _MEMORY * rough


def _moves(seed: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Makes days whose roughness is known, one longer than the moves."""
    rng = np.random.default_rng(seed)
    rough, moves = [_USUAL], []
    for shock in rng.standard_t(5, count) * np.sqrt(3 / 5):
        moves.append(shock * np.sqrt(rough[-1]))
        rough.append(_next(rough[-1], moves[-1]))
    return np.array(moves), np.array(rough)


def _prices(moves: np.ndarray, start: float = 100) -> pd.DataFrame:
    level = start * np.exp(np.concatenate([[0], np.cumsum(moves)]))
    days = pd.bdate_range("2018-01-02", periods=len(level))
    return pd.DataFrame({"Date": days, "Close": level})


def test_the_model_finds_the_weights_behind_the_days():
    """The mean of eight fits is close to the truth."""
    fits = []
    for seed in range(8):
        moves, rough = _moves(seed, 2500)
        days = _rough_days.Days(moves, moves**2)
        rule = _rough_days.fit(days)
        fits.append([rule.shock, rule.fall, rule.memory])
        found = rule.expected(days)
        assert np.corrcoef(found[100:], rough[100:])[0, 1] > 0.95
    assert np.mean(fits, axis=0) == pytest.approx(
        [_SHOCK, _FALL, _MEMORY], abs=0.03
    )


def test_the_losses_are_those_of_the_true_process():
    """Quantiles and chances agree with a simulation that knows it all."""
    ratios = []
    for seed in range(8):
        moves, rough = _moves(seed, 2500)
        found = markets.price_risk(_prices(moves)).ahead
        rng = np.random.default_rng(99)
        shocks = rng.standard_t(5, (40_000, 20)) * np.sqrt(3 / 5)
        now, played = np.full(40_000, rough[-1]), np.zeros((40_000, 20))
        for day in range(20):
            played[:, day] = shocks[:, day] * np.sqrt(now)
            now = _next(now, played[:, day])
        level = np.expm1(played.cumsum(axis=1))
        ratios.append(
            [
                found["loss_5%"][0] / -np.quantile(level[:, 0], 0.05),
                found["loss_1%"][0] / -np.quantile(level[:, 0], 0.01),
                found["loss_1%"][2] / -np.quantile(level[:, 19], 0.01),
                found["falls_10%"][2] / np.mean(level.min(axis=1) <= -0.1),
            ]
        )
    found = np.mean(ratios, axis=0)
    assert found[:3] == pytest.approx([1, 1, 1], abs=0.1)
    # A chance depends much more on the roughness than a loss does.
    assert found[3] == pytest.approx(1, abs=0.25)


def test_the_past_test_uses_no_later_day():
    """Changing the last days leaves every earlier line as it was."""
    moves, _ = _moves(0, 900)
    changed = moves.copy()
    changed[-10:] *= 20
    for way in _risk_tests.WAYS:
        before, after = (
            _risk_tests.replay(way, _rough_days.Days(some, some**2))
            for some in (moves, changed)
        )
        assert len(before) == 650
        # The first of the changed days is still judged by those before.
        pd.testing.assert_frame_equal(before[:-9], after[:-9])


def test_too_many_bad_days_are_named():
    """A price that suddenly turns rough breaks its lines."""
    rng = np.random.default_rng(1)
    moves = rng.normal(0, 0.005, 700)
    # Single jumps, so that yesterday doesn't warn of them.
    moves[300::12] = -0.06
    found = markets.price_risk(_prices(moves))
    facts = found.prices.iloc[0]
    assert facts["passed_1%"] > 2 * facts["tested"] * 0.01
    assert "may be low, so expect worse" in found.report()


def test_the_falls_are_worked_out_by_hand():
    """Two falls, of which one never ends."""
    path = [100, 110, 88, 99, 110, 120, 60, 90]
    level = np.concatenate(
        [100 + np.sin(np.arange(400)) * 1e-3, np.array(path, float)]
    )
    days = pd.date_range("2024-01-01", periods=len(level))
    found = markets.price_risk(pd.DataFrame({"date": days, "price": level}))
    first, second = found.falls.iloc[0], found.falls.iloc[1]
    assert first["fall"] == pytest.approx(0.5) and pd.isna(first["back"])
    assert second["fall"] == pytest.approx(0.2)
    assert (second["back"] - second["from"]).days == 3
    assert "It hasn't come back since." in found.report()
    assert "below its highest" in found.report()


def _hidden(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Makes days of two kinds, of which rough ones are 2.5 times as rough."""
    rng = np.random.default_rng(seed)
    rough, state = np.zeros(1500, bool), False
    for day in range(1500):
        state = rng.random() < (0.97 if state else 0.01)
        rough[day] = state
    return rng.normal(0, np.where(rough, 0.02, 0.008)), rough


def test_calm_and_rough_phases_are_found():
    """Nearly all days get the right state, and the report names today's."""
    shares = []
    for seed in range(6):
        moves, rough = _hidden(seed)
        states, found = _phases.fit(moves)
        shares.append((found == rough).mean())
        assert states.sizes == pytest.approx([0.008, 0.02], rel=0.15)
    assert np.mean(shares) > 0.94
    moves, rough = _hidden(0)
    found = markets.price_risk(_prices(moves))
    assert found.phases["steps"].sum() == 1500
    assert found.phases["phase"].iloc[-1] == ("rough" if rough[-1] else "calm")
    assert "Calm phases last" in found.report()


@pytest.mark.parametrize("seed", range(4))
def test_wide_tails_alone_make_no_phases(seed):
    """Rough days without any order belong to no phase."""
    rng = np.random.default_rng(seed)
    assert _phases.fit(rng.standard_t(4, 1500) * 0.01) is None
    assert _phases.fit(rng.normal(0, 0.01, 1500)) is None


def test_highs_and_lows_are_used_where_they_help():
    """Days made of many small steps show more than their close."""
    rng = np.random.default_rng(5)
    log_rough = np.zeros(1500)
    for day in range(1, 1500):
        log_rough[day] = 0.97 * log_rough[day - 1] + rng.normal(0, 0.25)
    size = 0.01 * np.exp(log_rough / 2)
    inside = rng.normal(0, 1, (1500, 80)) * size[:, None] / np.sqrt(80)
    level = np.cumsum(inside.ravel()).reshape(1500, 80)
    start = np.concatenate([[0], level[:-1, -1]])
    full = np.column_stack([start, level])
    prices = 50 * np.exp(
        np.column_stack(
            [start, full.max(axis=1), full.min(axis=1), level[:, -1]]
        )
    )
    data = pd.DataFrame(prices, columns=["Open", "High", "Low", "Close"])
    data.insert(0, "Date", pd.bdate_range("2020-01-01", periods=1500))
    found = markets.price_risk(data)
    assert "highs and lows" in found.prices["way"][0]
    # The same split in all four columns of the raw prices changes nothing.
    old = data.copy()
    old.loc[:699, ["Open", "High", "Low", "Close"]] *= 2
    warned = markets.price_risk(old)
    assert "as in a split" in warned.report()
    fixed = markets.price_risk(old.assign(**{"Adj Close": data["Close"]}))
    assert fixed.ahead["loss_1%"].tolist() == pytest.approx(
        found.ahead["loss_1%"].tolist()
    )


def test_several_prices_and_bars_within_days():
    """Hours become days, short prices are left out, and all are ranked."""
    rng = np.random.default_rng(2)
    parts = []
    for name, size in zip("ABCD", (0.001, 0.004, 0.002, 0.003)):
        hours = pd.date_range("2024-01-01", periods=24 * 320, freq="h")
        level = 10 * np.exp(np.cumsum(rng.normal(0, size, len(hours))))
        parts.append(
            pd.DataFrame({"time": hours, "symbol": name, "close": level})
        )
    parts.append(parts[0][:100].assign(symbol="E"))
    found = markets.price_risk(pd.concat(parts), ahead=(1, 3))
    assert found.prices["steps"].tolist() == [320] * 4
    usual = found.prices.set_index("name")["rough"]
    assert usual["B"] == pytest.approx(0.004 * np.sqrt(24), rel=0.15)
    said = found.report()
    places = [said.index(f"- {name}: ") for name in "BDCA"]
    assert places == sorted(places)
    assert "1 of the prices have fewer than 300" in said
    with pytest.raises(ValueError, match="No price has 300"):
        markets.price_risk(parts[-1])
    with pytest.raises(ValueError, match="no column x"):
        markets.price_risk(parts[0], price="x")


def test_the_menu_and_the_command(tmp_path, monkeypatch, capsys):
    """Prices lead to a forecast first and to their risk second."""
    path = tmp_path / "data.csv"
    _prices(_moves(0, 700)[0]).to_csv(path, index=False)
    questions = _questions.overview(path).questions
    assert questions[0].command[0] == "auto"
    assert questions[1].command == ("price-risk", str(path))
    monkeypatch.setattr(sys, "argv", ["falak-ml", "price-risk", str(path)])
    __main__.main()
    assert "How much could be lost" in capsys.readouterr().out
    folder = tmp_path / "data-price-risk"
    assert pd.read_csv(folder / "risk.csv")["ahead"].tolist() == [1, 5, 20]
    assert len(pd.read_csv(folder / "history.csv")) == 700
