# SPDX-License-Identifier: SUL-1.0
"""Checks the effect command and the list of methods."""

import argparse

import numpy as np
import pandas as pd
import pytest

from falak_ml import effects
from falak_ml._commands import effect
from falak_ml.effects import _spend_sampler


def _run(*words: str) -> None:
    parser = argparse.ArgumentParser()
    effect.add_arguments(parser)
    effect.execute(parser.parse_args(list(map(str, words))))


def _file(tmp_path):
    rng = np.random.default_rng(0)
    mail = np.arange(120) % 2
    sales = 5 + 3 * mail + rng.normal(size=120)
    path = tmp_path / "mail.csv"
    pd.DataFrame({"mail": mail, "sales": sales}).to_csv(path, index=False)
    return path


def test_command_writes_a_new_folder(tmp_path, capsys) -> None:
    """The report is printed and saved, and a second run stops early."""
    path = _file(tmp_path)
    words = [path, "--treatment", "mail", "--outcome", "sales", "--random"]
    _run(*words)
    text = capsys.readouterr().out
    assert "mail=1 raised sales by" in text
    folder = tmp_path / "mail-effect"
    assert (folder / "report.txt").read_text(encoding="utf-8").strip() in text
    board = pd.read_csv(folder / "leaderboard.csv").set_index("model")
    assert board.loc["adjusted", "low"] < 3 < board.loc["adjusted", "high"]
    opened = effects.EffectEstimator.load(folder / "effect.falak", trusted=True)
    assert opened.effect == pytest.approx(board.loc["adjusted", "effect"])
    with pytest.raises(ValueError, match="already exists"):
        _run(*words)


def test_command_plans_a_test_and_measures_it(tmp_path, capsys) -> None:
    """The plan names the places that the second run measures."""
    rng = np.random.default_rng(1)
    dates = pd.date_range("2025-01-01", periods=90)
    level = np.arange(90) / 10 + rng.normal(size=90)
    panel = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": f"shop {place}",
                    "ds": dates,
                    "y": 100 + level + rng.normal(size=90),
                }
            )
            for place in range(8)
        ]
    )
    path = tmp_path / "shops.csv"
    panel.to_csv(path, index=False)
    _run(path, "--days", 7, "--size", 0.05)
    folder = tmp_path / "shops-effect"
    plan = effects.RegionPlan.load(folder / "plan.falak", trusted=True)
    assert len(pd.read_csv(folder / "choices.csv")) > 1
    treated = panel["unique_id"].isin(plan.treat) & (panel["ds"] >= dates[-7])
    panel.assign(y=panel["y"] + 10 * treated).to_csv(path, index=False)
    place = ["--unit", *plan.treat, "--start", dates[-7].date()]
    _run(path, *place, "--output", tmp_path / "found")
    assert "The event raised" in capsys.readouterr().out
    board = pd.read_csv(tmp_path / "found" / "leaderboard.csv")
    used = board[board["used"]].iloc[0]
    assert used["effect"] == pytest.approx(10, abs=1) and used["low"] > 8


def test_places_are_found_in_a_list_of_orders(tmp_path, capsys) -> None:
    """Any column names work, and the named place shows the right column."""
    rng = np.random.default_rng(2)
    days = pd.date_range("2025-01-01", periods=120)
    orders = pd.MultiIndex.from_product(
        [(1, 2, 3, 4), ("milk", "bread"), days, range(2)],
        names=["Store", "Kind", "Day", "Copy"],
    ).to_frame(index=False)
    raised = (orders["Store"] == 4) & (orders["Day"] >= "2025-04-01")
    paid = rng.uniform(8, 12, len(orders)) + 6 * raised
    orders = orders.drop(columns="Copy").assign(
        Paid=[f"${value:.2f}" for value in paid],
        Day=orders["Day"].dt.strftime("%m/%d/%Y"),
    )
    path = tmp_path / "orders.csv"
    orders.to_csv(path, index=False, sep=";")
    _run(path, "--unit", 4, "--start", "2025-04-01")
    text = capsys.readouterr().out
    assert "Read 'Store' as the place, 'Day' as the date and 'Paid'" in text
    assert "Rows of the same place and date were added up." in text
    board = pd.read_csv(tmp_path / "orders-effect" / "leaderboard.csv")
    # Four sales a day bring 6 more each.
    used = board[board["used"]].iloc[0]
    assert used["effect"] == pytest.approx(24, abs=2)
    assert used["low"] < 24 < used["high"]


def test_command_splits_a_budget(tmp_path, monkeypatch, capsys) -> None:
    """Every table of a spend question is saved."""
    monkeypatch.setattr(_spend_sampler, "_STEPS", (30, 20))
    rng = np.random.default_rng(2)
    tv = rng.gamma(4, 25, 80)
    data = pd.DataFrame(
        {
            "week": pd.date_range("2024-01-01", periods=80, freq="7D"),
            "tv": [f"${value:,.2f}" for value in tv],
            "sales": 500 + tv + rng.normal(0, 5, 80),
        }
    )
    path = tmp_path / "ads.csv"
    data.to_csv(path, index=False)
    _run(path, "--spend", "tv", "--sales", "sales")
    assert "Spend on tv brought" in capsys.readouterr().out
    folder = tmp_path / "ads-effect"
    channel = pd.read_csv(folder / "channels.csv").iloc[0]
    assert channel["return_low"] < 1 < channel["return_high"]
    assert len(pd.read_csv(folder / "by_date.csv")) == 80
    assert (folder / "suggested_split.csv").exists()


def test_command_needs_one_question(tmp_path) -> None:
    """Options of two questions, or half of one, are refused."""
    path = _file(tmp_path)
    with pytest.raises(ValueError, match="Ask one question"):
        _run(path)
    with pytest.raises(ValueError, match="go together"):
        _run(path, "--treatment", "mail")
    assert not (tmp_path / "mail-effect").exists()


def test_every_listed_method_can_be_picked() -> None:
    """The list and the functions agree on the names."""
    table = effects.models()
    assert not table.duplicated(["used_by", "name"]).any()
    for owner, names in table.groupby("used_by")["name"]:
        with pytest.raises(ValueError, match="Expected models") as error:
            if owner == "EffectEstimator":
                effects.EffectEstimator("t", "y").fit(
                    pd.DataFrame({"t": [0, 1] * 20, "y": np.arange(40.0)}),
                    ["none"],
                )
            elif owner == "UpliftPredictor":
                effects.UpliftPredictor("t", "y").fit(
                    pd.DataFrame(
                        {
                            "t": [0, 1] * 20,
                            "y": np.arange(40.0),
                            "x": np.random.default_rng(0).normal(size=40),
                        }
                    ),
                    ["none"],
                )
            elif owner == "event_effect":
                panel = pd.DataFrame(
                    {"unique_id": "a", "ds": range(40), "y": np.arange(40.0)}
                )
                effects.event_effect(panel, "a", 30, models=["none"])
            else:
                effects.spend_effect(
                    pd.DataFrame(), ["x"], "y", models=["none"]
                )
        for name in names:
            assert name in str(error.value)
