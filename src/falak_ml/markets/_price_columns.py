# SPDX-License-Identifier: SUL-1.0
"""Finds prices over time in a table from any vendor."""

import re

import numpy as np
import pandas as pd

from falak_ml.markets import _market_columns as columns

_TIMES = ("date", "datetime", "timestamp", "time", "day", "ts", "moment")
_NAMES = (
    "ticker symbol",
    "symbol",
    "ticker",
    "asset",
    "instrument",
    "pair",
    "coin",
    "contract",
    "name",
)
_CLOSES = (
    "adj close",
    "adjusted close",
    "close",
    "settle",
    "settlement",
    "closing",
    "nav",
    "last",
    "price",
    "mid",
    "value",
)
# These words are about trading, so that a table with them has market prices.
_SURE = _CLOSES[:5]
# A column per price is often named SPY, BRK.B, BTC-USD or EURUSD=X.
_TICKER = re.compile(r"\^?[A-Z]{1,6}([-./=][A-Z]{1,4})?")
# Largest step of a price, as a part of how far it goes in all.
_STEP = 0.3
_BANNED = {"volume", "time", "date", "change", "return", "size", "previous"}


def find(frame: pd.DataFrame, price: str | None = None) -> dict[str, str]:
    """Maps moment, close, open, high, low and name to columns."""
    if price is not None and price not in frame:
        raise ValueError(f"The table has no column {price}")
    wanted = {
        "moment": columns.pick(frame, _TIMES),
        "close": price or columns.pick(frame, _CLOSES, _BANNED),
        "name": columns.pick(frame, _NAMES, _BANNED),
    }
    for part in ("open", "high", "low"):
        banned = {*_BANNED, "interest", "close"}
        wanted[part] = columns.pick(frame, (part,), banned)
    return {part: name for part, name in wanted.items() if name is not None}


def recognized(frame: pd.DataFrame) -> bool:
    """Tells whether a table surely holds the prices of a market."""
    return (
        columns.pick(frame, _TIMES) is not None
        and columns.pick(frame, _SURE, _BANNED) is not None
    )


def read(frame: pd.DataFrame, price: str | None = None) -> pd.DataFrame:
    """Returns moment, name and close, with open, high and low if known.

    Raises:
        ValueError: If a part is missing.
    """
    found = find(frame, price)
    if "moment" not in found:
        raise ValueError("The table has no column with the date")
    if "close" not in found:
        raise ValueError("Can't tell which column is the price. Name it")
    prices = pd.DataFrame({"moment": columns.moments(frame[found["moment"]])})
    name = found.get("name")
    prices["name"] = "" if name is None else frame[name].astype(str)
    parts = ["close"]
    if {"open", "high", "low"} <= found.keys():
        parts += ["open", "high", "low"]
    for part in parts:
        prices[part] = columns.numbers(frame[found[part]])
    if len(parts) > 1 and "adj" in str(found["close"]).lower():
        prices = _adjusted(frame, prices, found["close"])
    return prices


def _adjusted(
    frame: pd.DataFrame, prices: pd.DataFrame, used: str
) -> pd.DataFrame:
    """Puts open, high and low on the scale of the adjusted close."""
    rest = frame.drop(columns=used)
    raw = columns.pick(rest, ("close",), _BANNED)
    if raw is None:
        return prices.drop(columns=["open", "high", "low"])
    scale = prices["close"] / columns.numbers(frame[raw])
    for part in ("open", "high", "low"):
        prices[part] *= scale
    return prices


def side_by_side(frame: pd.DataFrame) -> list[str]:
    """Returns the columns of a table that has one price per column."""
    if columns.pick(frame, _TIMES) is None:
        return []
    if any(columns.pick(frame, (word,)) for word in (*_SURE, *_NAMES)):
        return []
    when = columns.pick(frame, _TIMES)
    return [name for name in frame if name != when and _positive(frame[name])]


def _positive(values: pd.Series) -> bool:
    """Tells whether a column has only numbers above zero, or blanks."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return False
    try:
        found = columns.numbers(values)
    except ValueError:
        return False
    lost = found.isna() & values.notna()
    return bool(found.notna().any() and not lost.any() and found.min() > 0)


def several(frame: pd.DataFrame) -> bool:
    """Tells whether a table surely holds the prices of several things."""
    if recognized(frame):
        name = columns.pick(frame, _NAMES, _BANNED)
        return name is not None and frame[name].nunique() > 1
    names = side_by_side(frame)
    known = [
        name
        for name in names
        if _TICKER.fullmatch(str(name)) and _wanders(frame[name])
    ]
    return len(names) > 1 and len(known) > len(names) / 2


def _wanders(values: pd.Series) -> bool:
    """Tells prices from sales, which return to a level after each move."""
    logs = np.log(columns.numbers(values).dropna())
    return bool(logs.diff().std() < _STEP * logs.std())


def table(frame: pd.DataFrame) -> pd.DataFrame:
    """Returns one column per price and one row per day or step.

    Raises:
        ValueError: If the table doesn't hold at least two prices.
    """
    names = side_by_side(frame)
    if len(names) > 1:
        when = columns.moments(frame[columns.pick(frame, _TIMES)])
        wide = frame[names].apply(columns.numbers).set_axis(when, axis=0)
    else:
        prices = read(frame)
        good = prices["moment"].notna() & prices["close"].gt(0)
        wide = prices[good].pivot_table(
            index="moment", columns="name", values="close", aggfunc="last"
        )
    wide = wide[wide.index.notna()].sort_index()
    if wide.shape[1] < 2:
        raise ValueError("The table needs at least two prices")
    return wide.groupby(level=0).last()


def daily(rows: pd.DataFrame, fewest: int) -> pd.DataFrame:
    """Turns bars within days into days if there are enough of them.

    Args:
        rows: Prices of one instrument in order of time.
        fewest: Days that are enough.
    """
    days = rows["moment"].dt.normalize()
    if days.nunique() == len(rows) or days.nunique() < fewest:
        return rows
    ways = {"close": "last", "open": "first", "high": "max", "low": "min"}
    if "open" not in rows:
        prices = rows.groupby(days)["close"]
        return prices.agg(
            close="last", open="first", high="max", low="min"
        ).reset_index()
    return rows.groupby(days).agg(ways).reset_index()


def sizes(rows: pd.DataFrame) -> np.ndarray | None:
    """Returns the variance that open, high and low show for each step.

    It adds the jump since the last close to what the day itself shows (Garman
    and Klass 1980).

    Args:
        rows: Prices of one instrument.
    """
    if "open" not in rows:
        return None
    logs = np.log(rows[["open", "high", "low", "close"]].to_numpy()).T
    start, high, low, end = logs[:, 1:]
    jump = start - logs[3, :-1]
    inside = (high - low) ** 2 / 2 - (2 * np.log(2) - 1) * (end - start) ** 2
    found = jump**2 + np.maximum(inside, 0)
    sound = (high >= np.maximum(start, end) - 1e-9) & (
        low <= np.minimum(start, end) + 1e-9
    )
    if not np.isfinite(found).all() or sound.mean() < 0.99 or not found.any():
        return None
    return found
