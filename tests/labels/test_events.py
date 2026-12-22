# SPDX-License-Identifier: SUL-1.0
"""Labels for whole tables of trades on artificial prices."""

import datetime
import decimal

import numpy as np
import pandas as pd
import pytest

from falak_ml.labels import events
from falak_ml.labels import triple_barrier

_START = pd.Timestamp("2024-01-01", tz="America/New_York")
_SIDES = {1: "LONG", -1: "SHORT"}


def _bars(seed: int, opens: bool) -> pd.DataFrame:
    """Draws whole-number prices so that many bars touch a barrier exactly."""
    rng = np.random.default_rng(seed)
    parts = []
    for name in "ab":
        days = np.sort(rng.choice(160, 120, replace=False))
        close = 100 + rng.integers(-6, 7, 120).cumsum() % 40
        first = np.r_[close[0], close[:-1]] + rng.integers(-6, 7, 120)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": _START + pd.to_timedelta(days, "D"),
                    "open": first,
                    "high": np.maximum(first, close) + rng.integers(0, 6, 120),
                    "low": np.minimum(first, close) - rng.integers(0, 6, 120),
                    "close": close,
                }
            )
        )
    bars = pd.concat(parts, ignore_index=True)
    return bars if opens else bars.drop(columns="open")


@pytest.mark.parametrize("opens", (True, False))
def test_matches_the_single_trade_rules(opens: bool) -> None:
    """Checks every label against the exact decimal version.

    Args:
        opens: Whether the bars include opening prices.
    """
    bars = _bars(3, opens)
    trades = bars[["unique_id", "ds"]].sample(frac=1, random_state=1)
    trades["side"] = np.where(np.arange(len(trades)) % 2, 1, -1)
    holding = datetime.timedelta(days=9)
    result = events.label_events(
        trades,
        bars.sample(frac=1, random_state=2),
        profit=0.1,
        stop=0.05,
        holding=holding,
    )
    pd.testing.assert_frame_equal(result[list(trades)], trades)
    config = triple_barrier.TripleBarrierConfig(
        decimal.Decimal("0.1"), decimal.Decimal("0.05"), holding
    )
    history = {
        name: [
            triple_barrier.Bar(
                row["ds"],
                *(
                    decimal.Decimal(row[key])
                    for key in ("high", "low", "close")
                ),
                decimal.Decimal(row["open"]) if opens else None,
            )
            for row in rows.to_dict("records")
        ]
        for name, rows in bars.groupby("unique_id")
    }
    closes = bars.set_index(["unique_id", "ds"])["close"]
    for row in result.to_dict("records"):
        price = closes[row["unique_id"], row["ds"]]
        expected = triple_barrier.apply_triple_barrier(
            entry_price=decimal.Decimal(int(price)),
            direction=_SIDES[row["side"]],
            entry_at=row["ds"],
            bars=history[row["unique_id"]],
            config=config,
        )
        assert row["entry_price"] == price
        if expected is None:
            assert row["barrier"] == "open"
            assert pd.isna(row["label"]) and pd.isna(row["exit_at"])
            assert np.isnan(row["return"]) and np.isnan(row["exit_price"])
            continue
        assert row["label"] == expected.label
        assert row["barrier"] == expected.hit_barrier
        assert row["exit_at"] == expected.hit_at
        assert row["double_touch"] == expected.double_touch
        assert row["bars"] == expected.bars_to_hit - (expected.label == 0)
        assert row["return"] == pytest.approx(float(expected.realized_return))
    assert set(result["barrier"]) == {"pt", "sl", "vertical", "open"}
    assert result["double_touch"].any()


def _daily(rows: list[tuple[int, int, int, int]]) -> pd.DataFrame:
    """Builds daily bars from open, high, low and close."""
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    return frame.assign(
        unique_id="x", ds=pd.date_range("2024-01-01", periods=len(rows))
    )


def test_overnight_gap_records_the_real_loss() -> None:
    """A 2% stop cannot save a stock that opens 20% lower."""
    bars = _daily([(99, 101, 98, 100), (80, 81, 78, 79)])
    trade = bars[["unique_id", "ds"]].head(1)
    limits = {"profit": 0.04, "stop": 0.02, "holding": 5}
    result = events.label_events(trade, bars, **limits).iloc[0]
    assert (result["label"], result["exit_price"]) == (-1, 80)
    assert result["return"] == pytest.approx(-0.2)
    hopeful = events.label_events(trade, bars.drop(columns="open"), **limits)
    assert hopeful["return"].item() == pytest.approx(-0.02)


def test_holding_in_bars_exits_at_that_close() -> None:
    """A two-bar limit exits at the second close after entry."""
    bars = _daily([(100, 101, 99, 100)] * 3 + [(100, 104, 99, 103)])
    trades = bars[["unique_id", "ds"]].assign(profit=[0.5, 0.5, 0.04, 0.5])
    result = events.label_events(trades, bars, stop=0.5, holding=2)
    assert result["barrier"].tolist() == ["vertical", "vertical", "pt", "open"]
    assert result["exit_at"].tolist()[:3] == bars["ds"].tolist()[2:] + [
        bars["ds"].iloc[3]
    ]
    assert result["bars"].tolist() == [2, 2, 1, 0]
    assert result["return"].iloc[:3].tolist() == pytest.approx([0, 0.03, 0.04])
    assert result["label"].iloc[:3].tolist() == [0, 0, 1]


def test_price_column_replaces_the_close() -> None:
    """An entry between two closes needs its own price."""
    bars = _daily([(100, 101, 99, 100), (100, 111, 99, 110)])
    trade = pd.DataFrame(
        {"unique_id": ["x"], "ds": [pd.Timestamp("2024-01-01 09:30")]}
    )
    limits = {"profit": 0.1, "stop": 0.5, "holding": 1}
    with pytest.raises(ValueError, match="price column"):
        events.label_events(trade, bars, **limits)
    result = events.label_events(trade.assign(price=101), bars, **limits)
    assert result["label"].item() == 0
    assert result["return"].item() == pytest.approx(9 / 101)


@pytest.mark.parametrize(
    "changes,bar_changes,limits,message",
    (
        ({"side": 2}, {}, {}, "side"),
        ({"unique_id": "y"}, {}, {}, "unique_id"),
        ({"ds": pd.NaT}, {}, {}, "missing"),
        ({"ds": _START}, {}, {}, "aware"),
        ({}, {"ds": pd.Timestamp("2024-01-01")}, {}, "one bar per time"),
        ({}, {"open": 500}, {}, "low <= open"),
        ({}, {"high": np.inf}, {}, "finite"),
        ({}, {}, {"profit": None}, "Pass profit"),
        ({}, {}, {"stop": -1}, "positive stop"),
        ({}, {}, {"holding": 0}, "holding"),
        ({}, {}, {"holding": True}, "holding"),
    ),
)
def test_invalid_tables(
    changes: dict, bar_changes: dict, limits: dict, message: str
) -> None:
    """Checks that unusable trades or bars are named.

    Args:
        changes: Replaced event columns.
        bar_changes: Replaced bar columns.
        limits: Replaced barriers.
        message: Expected part of the error.
    """
    bars = _daily([(100, 101, 99, 100)] * 3)
    trades = bars[["unique_id", "ds"]].head(1).assign(**changes)
    defaults = {"profit": 0.1, "stop": 0.1, "holding": 1}
    with pytest.raises(ValueError, match=message):
        events.label_events(
            trades, bars.assign(**bar_changes), **defaults | limits
        )


def test_missing_columns() -> None:
    """A missing price column is named."""
    bars = _daily([(100, 101, 99, 100)])
    with pytest.raises(ValueError, match="low"):
        events.label_events(
            bars, bars.drop(columns="low"), profit=1, stop=0.5, holding=1
        )
