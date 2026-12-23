# SPDX-License-Identifier: SUL-1.0
"""Skill is told from luck, and honest chances from wrong ones."""

import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import __main__
from falak_ml import forecast
from falak_ml import tables
from falak_ml._commands import _questions

_DAYS = pd.bdate_range("2024-01-01", periods=400)


def _results(sharpe: float, count: int = 1, seed: int = 0) -> pd.DataFrame:
    """Makes daily returns whose first column has the given yearly Sharpe."""
    noise = np.random.default_rng(seed).standard_normal((400, count))
    noise = (noise - noise.mean(0)) / noise.std(0, ddof=1)
    noise[:, 0] += sharpe / np.sqrt(252)
    names = [f"strategy_{number}" for number in range(count)]
    return pd.DataFrame(noise / 100, columns=names).assign(date=_DAYS)


def test_only_real_skill_passes():
    """No return means no skill, and more tries demand more."""
    data = _results(2.5)
    found = forecast.check_strategy(data)
    assert found.convincing
    assert found.table["sharpe"][0] == pytest.approx(2.5, rel=0.02)
    assert "better than luck" in found.report()
    many = forecast.check_strategy(data, tried=1000)
    assert not many.convincing
    assert many.table["needed"][0] > 400
    assert "1,000 ideas" in many.report()
    assert forecast.check_strategy(_results(0)).table["chance"][0] <= 0.51


def test_the_best_of_many_has_to_repeat_itself():
    """Every column counts as a try, and halves of the time have to agree."""
    noise = _results(0, count=12)
    lucky = forecast.check_strategy(noise)
    assert lucky.tried == 12
    assert not lucky.convincing
    real = forecast.check_strategy(_results(5, count=12))
    assert real.table["strategy"][0] == "strategy_0"
    assert real.overfit < 0.1 < lucky.overfit


def test_a_loss_is_no_skill():
    """The report doesn't talk about luck after a loss."""
    found = forecast.check_strategy(_results(-2))
    assert found.table["chance"][0] == 0
    assert np.isnan(found.table["needed"][0])
    assert "lost money" in found.report()


def _trades() -> pd.DataFrame:
    """Makes a few trades on two days, a Friday and the next Tuesday."""
    count = 40
    ends = np.repeat(
        pd.to_datetime(["2026-01-02 15:00", "2026-03-03 9:30"]), 20
    )
    return pd.DataFrame(
        {
            "Symbol": "ES",
            "Side": ["Long", "Short"] * (count // 2),
            "Contracts": 2,
            "Entry Time": ends - pd.Timedelta(3, "D"),
            "Exit Time": ends,
            "Entry Price": 100.0,
            "Exit Price": [101.0, 99.5] * (count // 2),
        }
    )


def test_trades_become_days_with_their_profit():
    """Two long contracts make 2 and two short ones make 1."""
    found = forecast.check_strategy(_trades())
    days = found.days.set_index("date")["profit"]
    assert days["2026-01-02"] == days["2026-03-03"] == 30
    assert days.drop(["2026-01-02", "2026-03-03"]).eq(0).all()
    assert (days.index.day_of_week < 5).all()
    assert "Without its 5 best periods" in found.report()


def test_an_account_is_read_as_returns():
    """The value of an account is not added up."""
    returns = _results(2.5)["strategy_0"]
    equity = pd.DataFrame(
        {"Date": _DAYS, "Equity": 1e4 * (1 + returns).cumprod()}
    )
    found = forecast.check_strategy(equity)
    np.testing.assert_allclose(found.days["Equity"], returns[1:], atol=1e-12)


def test_money_can_be_typed_as_text():
    """P&L with a dollar sign and brackets for losses is common."""
    gain = np.where(np.arange(60) % 3 == 0, "($1,250.50)", "$1,000.00")
    data = pd.DataFrame({"Closed": _DAYS[:60], "Net P&L": gain})
    found = forecast.check_strategy(data)
    assert found.table["total"][0] == pytest.approx(40_000 - 20 * 1250.5)


@pytest.mark.parametrize(
    "data, words",
    [
        (pd.DataFrame({"date": _DAYS, "size": 1.0}), "No column holds results"),
        (pd.DataFrame({"return": [0.1, -0.1]}), "No column of dates"),
        (_results(1)[:10], "10 periods can't tell"),
    ],
)
def test_too_little_to_judge_is_said(data, words):
    """Each error names what is missing."""
    with pytest.raises(ValueError, match=words):
        forecast.check_strategy(data)
    with pytest.raises(ValueError, match="tried"):
        forecast.check_strategy(_results(1), tried=0)


def _markets(real, count: int = 2000) -> pd.DataFrame:
    """Makes contracts that settle with the chance real(price)."""
    rng = np.random.default_rng(3)
    price = rng.uniform(3, 97, count).round()
    settled = rng.random(count) < real(price / 100)
    return pd.DataFrame(
        {"yes_price": price, "result": np.where(settled, "yes", "no")}
    )


@pytest.mark.parametrize(
    "real, words",
    [
        (lambda p: p, "No sign that the chances are off"),
        (lambda p: p * 0.85, "too high on average"),
        (lambda p: 0.5 + 0.6 * (p - 0.5), "too close to 0% and 100%"),
        (lambda p: np.clip(0.5 + 1.3 * (p - 0.5), 0, 1), "too close to 50%"),
    ],
)
def test_each_way_of_being_off_is_named(real, words):
    """Cents are read as chances, and honest ones pass."""
    found = tables.check_chances(_markets(real))
    assert words in found.report()
    assert found.honest == words.startswith("No sign")
    assert found.table["rows"].sum() == found.count == 2000


def test_bands_hold_what_happened():
    """The Brier score and the shares are those of a hand count."""
    data = pd.DataFrame({"p": [0.2, 0.4, 0.9] * 20, "won": [0, 1, 1] * 20})
    found = tables.check_chances(data, chance="p", outcome="won")
    assert found.brier == pytest.approx((0.04 + 0.36 + 0.01) / 3)
    assert found.usual == pytest.approx(2 / 9)
    hits = found.table["happened"] * found.table["rows"]
    assert hits.sum() == pytest.approx(40)
    assert hits.iloc[0] == 0


def test_chances_need_an_outcome():
    """Three answers, or numbers beyond 100, are no chances."""
    data = _markets(lambda p: p)
    with pytest.raises(ValueError, match="Can't tell which column"):
        tables.check_chances(data.drop(columns="result"))
    with pytest.raises(ValueError, match="needs chances"):
        tables.check_chances(
            data.assign(yes_price=data["yes_price"] * 50), chance="yes_price"
        )
    with pytest.raises(ValueError, match="at least 30"):
        tables.check_chances(data[:20])


@pytest.mark.parametrize(
    "data, command",
    [
        (_trades(), "check-strategy"),
        (_results(1, count=2), "check-strategy"),
        (_markets(lambda p: p), "check-chances"),
        # A shop counts goods that came back, and has a profit.
        (
            pd.DataFrame({"date": _DAYS, "sales": 9.5, "returns": range(400)}),
            "auto",
        ),
        (pd.DataFrame({"date": _DAYS, "profit": range(1, 401)}), "auto"),
    ],
)
def test_the_menu_knows_trading_from_a_shop(data, command, tmp_path):
    """A file of results leads to the check, and a shop to a forecast."""
    path = tmp_path / "data.csv"
    data.to_csv(path, index=False)
    question = _questions.overview(path).questions[0]
    assert question.command[0] == command
    assert question.ready


@pytest.mark.parametrize(
    "command, data, table",
    [
        ("check-strategy", _results(2.5), "strategies.csv"),
        ("check-chances", _markets(lambda p: p), "chances.csv"),
    ],
)
def test_the_commands_save_their_report(
    command, data, table, tmp_path, monkeypatch, capsys
):
    """The folder has the report that was printed and its table."""
    path = tmp_path / "data.csv"
    data.to_csv(path, index=False)
    monkeypatch.setattr(sys, "argv", ["falak-ml", command, str(path)])
    __main__.main()
    folder = tmp_path / f"data-{command}"
    report = (folder / "report.txt").read_text(encoding="utf-8")
    assert report.strip() in capsys.readouterr().out
    assert len(pd.read_csv(folder / table))
