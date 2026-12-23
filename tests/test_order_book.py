# SPDX-License-Identifier: SUL-1.0
"""Tests that an order book is judged by what it was made with."""

import sys

import numpy as np
import pandas as pd
import pytest

from falak_ml import __main__
from falak_ml import markets
from falak_ml._commands import _questions
from falak_ml.markets import _book_columns
from falak_ml.markets import _book_signals

_TICK = 0.01


def _book(link: float, seed: int = 0, count: int = 12_000) -> pd.DataFrame:
    """Makes a book whose larger side pulls the price, by link.

    Each fifth update moves the price by one tick. The chance to go up is
    0.5 + link * imbalance.
    """
    rng = np.random.default_rng(seed)
    push = np.zeros(count)
    for place, step in enumerate(rng.normal(0, 0.44, count - 1), start=1):
        push[place] = 0.9 * push[place - 1] + step
    share = 1 / (1 + np.exp(-1.5 * push))
    up = rng.random(count) < 0.5 + link * (2 * share - 1)
    steps = (rng.random(count) < 0.2) * np.where(up, 1, -1)
    middle = 100 + _TICK * np.concatenate([[0], np.cumsum(steps[:-1])])
    total = rng.gamma(4, 100, count)
    start = pd.Timestamp("2026-12-01")
    return pd.DataFrame(
        {
            "ts": start + pd.to_timedelta(np.arange(count), unit="s"),
            "bidPrice": (middle - _TICK).round(2),
            "bidSize": total * share + 1,
            "askPrice": (middle + _TICK).round(2),
            "askSize": total * (1 - share) + 1,
        }
    )


def test_a_book_that_pulls_the_price_is_told_from_one_that_does_not():
    """The share of right moves is the one that the book was made with."""
    data = _book(0.3)
    found = markets.read_order_book(data)
    first = found.tests.iloc[0]
    assert first["ahead"] == 1 and first["seconds"] == 1
    assert first["chance"] < 1e-4
    share = data["bidSize"] / (data["bidSize"] + data["askSize"])
    best = 0.5 + 0.3 * (2 * share - 1).abs().mean()
    assert first["low"] < best < first["high"]
    # A tick is worth less than the spread of two.
    assert first["caught"] < first["cost"]
    assert "less than the" in found.report()
    nothing = markets.read_order_book(_book(0.0))
    assert (nothing.tests["chance"] > 0.05).all()
    assert "no sign of it" in nothing.report()


def test_luck_is_rarely_called_a_signal():
    """Books without any link raise few alarms."""
    alarms = sum(
        min(
            test.chance
            for test in _book_signals.tests(
                _book_signals.features(
                    _book_columns.read(_book(0.0, seed, 4000))
                )
            )
        )
        < 0.05
        for seed in range(40)
    )
    assert alarms <= 6


def test_the_pressure_is_worked_out_by_hand():
    """Three updates give the published numbers."""
    data = pd.DataFrame(
        {
            "moment": pd.date_range("2026-01-01", periods=3, freq="s"),
            "name": "",
            "bid_price_0": [99.0, 99.0, 100.0],
            "bid_size_0": [30.0, 50.0, 20.0],
            "ask_price_0": [101.0, 101.0, 102.0],
            "ask_size_0": [10.0, 50.0, 80.0],
        }
    )
    found = _book_signals.features(data)
    assert found["micro"].tolist() == pytest.approx([100.5, 100.0, 100.4])
    assert found["imbalance"].tolist() == pytest.approx([0.5, 0.0, -0.6])
    assert found["spread_bps"][0] == pytest.approx(200)
    # 20 more to buy and 40 more to sell, then the bid steps up by 20 and the
    # 50 that were for sale are gone.
    assert (found["flow"] * 50).tolist() == pytest.approx([0, -20, 70])


@pytest.mark.parametrize(
    "names",
    [
        ("bid_px_00", "bid_sz_00", "ask_px_00", "ask_sz_00"),
        ("bids[0].price", "bids[0].amount", "asks[0].price", "asks[0].amount"),
        ("best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty"),
        ("b", "B", "a", "A"),
        ("Bid", "Bid Volume", "Offer", "Offer Volume"),
    ],
)
def test_vendors_write_the_columns_in_their_own_way(names):
    """All of them give the same book."""
    data = _book(0.0, count=20)
    data["ts"] = data["ts"].astype("datetime64[ns]")
    given = data.rename(columns=dict(zip(data.columns[1:], names)))
    # Seconds since 1970 in billionths, as some vendors write them.
    given["ts"] = given["ts"].astype("int64")
    given["bid_ct_00"] = 3
    pd.testing.assert_frame_equal(
        _book_columns.read(given), _book_columns.read(data)
    )
    assert _book_columns.recognized(given)


def test_deeper_levels_add_to_the_pressure():
    """Level 1 is the best one if the table has no level 0."""
    data = _book(0.0, count=20)
    data.columns = ["ts", "bid1", "bidSize1", "ask1", "askSize1"]
    data["bid2"], data["bidSize2"] = data["bid1"] - 1, 5000.0
    data["ask2"], data["askSize2"] = data["ask1"] + 1, 1.0
    found = _book_signals.features(_book_columns.read(data))
    assert (found["depth_imbalance"] > 0.7).all()
    assert (found["imbalance"] < 0.7).any()


def test_impossible_updates_are_counted_and_left_out():
    """Each reason is named, and small instruments are skipped."""
    data = _book(0.0, count=1500).assign(symbol="AAA")
    data.loc[3, "bidPrice"] = 200
    data.loc[[7, 8], "askSize"] = 0
    small = data[:50].assign(symbol="BBB")
    found = markets.read_order_book(pd.concat([data, small]))
    assert found.problems["bid at or above the ask"] == 2
    assert found.problems["no size"] == 4
    assert set(found.updates["name"]) == {"AAA"}
    assert "47 updates were left out: fewer than 1,000" in found.report()
    with pytest.raises(ValueError, match="No instrument"):
        markets.read_order_book(small)
    with pytest.raises(ValueError, match="best bid and ask"):
        markets.read_order_book(data.drop(columns="bidSize"))


def test_a_fee_is_paid_twice():
    """Getting in and getting out both cost it."""
    data = _book(0.3)
    free = markets.read_order_book(data, ahead=(1,)).tests["cost"][0]
    paid = markets.read_order_book(data, ahead=(1,), fee=0.001)
    assert paid.tests["cost"][0] == pytest.approx(free + 20)
    assert "0.100% each" in paid.report()


def test_the_menu_and_the_command(tmp_path, monkeypatch, capsys):
    """A file of bids and asks leads to the test, which saves its tables."""
    path = tmp_path / "data.csv"
    _book(0.3, count=3000).to_csv(path, index=False)
    question = _questions.overview(path).questions[0]
    assert question.command == ("order-book", str(path))
    monkeypatch.setattr(
        sys, "argv", ["falak-ml", "order-book", str(path), "--ahead", "1", "5"]
    )
    __main__.main()
    folder = tmp_path / "data-order-book"
    assert "5 updates ahead" in capsys.readouterr().out
    assert len(pd.read_csv(folder / "updates.csv")) == 3000
    assert pd.read_csv(folder / "signals.csv")["ahead"].tolist() == [1, 5]
