# SPDX-License-Identifier: SUL-1.0
"""Triple-barrier labels for a whole table of trades."""

import dataclasses
import datetime
import numbers

import numpy as np
import pandas as pd

_KEYS = ["unique_id", "ds"]


@dataclasses.dataclass(frozen=True)
class _Matches:
    """Places every trade among the sorted price bars.

    Attributes:
        bars: Price bars sorted by series and time.
        closed: Closing time of each bar.
        first: First bar after each entry.
        end: Bar that ends each search, exclusive.
        expired: Whether the bars reach each time limit.
        deadline: Time limits, or None if bars are counted.
        priced: Whether a bar closes at each entry time.
    """

    bars: pd.DataFrame
    closed: pd.DatetimeIndex
    first: np.ndarray
    end: np.ndarray
    expired: np.ndarray
    deadline: pd.DatetimeIndex | None
    priced: np.ndarray


def _numbers(
    frame: pd.DataFrame, name: str, default: float | None
) -> np.ndarray:
    """Reads a positive column, or repeats its default."""
    if name in frame:
        values = pd.to_numeric(frame[name]).to_numpy(float, na_value=np.nan)
    elif default is None:
        raise ValueError(f"Pass {name} or add a {name} column to the events")
    else:
        values = np.full(len(frame), default, float)
    if not (np.isfinite(values) & (values > 0)).all():
        raise ValueError(f"Expected finite, positive {name} values")
    return values


def _instants(
    events: pd.DataFrame, bars: pd.DataFrame
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Puts entry and bar times on one clock."""
    times = [pd.DatetimeIndex(frame["ds"]) for frame in (events, bars)]
    if any(index.hasnans for index in times):
        raise ValueError("Times cannot be missing")
    if (times[0].tz is None) != (times[1].tz is None):
        raise ValueError("Cannot mix aware and naive timestamps")
    if times[0].tz is not None:
        times = [index.tz_convert("UTC") for index in times]
    return times[0].as_unit("ns"), times[1].as_unit("ns")


def _prices(bars: pd.DataFrame) -> dict[str, np.ndarray]:
    """Checks bar ranges and reads their prices."""
    names = ["high", "low", "close"] + ["open"] * ("open" in bars)
    prices = {
        name: pd.to_numeric(bars[name]).to_numpy(float, na_value=np.nan)
        for name in names
    }
    for name in names[2:]:
        inside = prices["low"] <= prices[name]
        if not (inside & (prices[name] <= prices["high"])).all():
            raise ValueError(f"Bar prices must satisfy low <= {name} <= high")
    if not all(np.isfinite(values).all() for values in prices.values()):
        raise ValueError("Bar prices must be finite")
    return prices


def _walk(
    side: np.ndarray,
    barriers: tuple[np.ndarray, np.ndarray],
    span: tuple[np.ndarray, np.ndarray],
    prices: dict[str, np.ndarray],
) -> tuple[np.ndarray, ...]:
    """Finds each trade's first touch, one bar at a time.

    Args:
        side: 1 for long trades and -1 for short trades.
        barriers: Profit and stop prices.
        span: First bar after entry and the bar that ends the search.
        prices: Bar prices sorted by series and time.

    Returns:
        Label, exit price, exit bar and whether one bar held both prices.
    """
    count = len(side)
    label = np.zeros(count, np.int8)
    fill, where = np.full(count, np.nan), np.full(count, -1)
    both = np.zeros(count, bool)
    first, stop = span
    # Rounding must not hide a price that equals its barrier.
    slack = 1e-12 * np.abs(barriers)
    # Multiplying by the side turns a short trade into a long one.
    target, floor = (side * np.asarray(barriers)) + np.array(
        [[-1], [1]]
    ) * slack
    active = np.flatnonzero(first < stop)
    step = 0
    while active.size:
        bar, sign = first[active] + step, side[active]
        long = sign == 1
        best = sign * np.where(long, prices["high"][bar], prices["low"][bar])
        worst = sign * np.where(long, prices["low"][bar], prices["high"][bar])
        won, lost = best >= target[active], worst <= floor[active]
        tied = won & lost
        price = np.where(lost, barriers[1][active], barriers[0][active])
        if "open" in prices:
            # The open trades first, so it settles the order and the price.
            opening = prices["open"][bar]
            above = sign * opening >= target[active]
            below = sign * opening <= floor[active]
            gapped = above | below
            lost = np.where(gapped, below, lost)
            tied &= ~gapped
            price = np.where(gapped, opening, price)
        done = won | lost
        rows = active[done]
        label[rows] = np.where(lost[done], -1, 1)
        fill[rows], where[rows] = price[done], bar[done]
        both[rows] = tied[done]
        step += 1
        active = active[~done]
        active = active[first[active] + step < stop[active]]
    return label, fill, where, both


def _match(
    events: pd.DataFrame,
    bars: pd.DataFrame,
    holding: int | datetime.timedelta,
) -> _Matches:
    """Finds the bars that each trade can use."""
    entered, closed = _instants(events, bars)
    ids = pd.Index(bars["unique_id"].unique())
    series = ids.get_indexer(events["unique_id"])
    if (series < 0).any():
        raise ValueError("Every event needs price bars for its unique_id")
    codes = ids.get_indexer(bars["unique_id"])
    order = np.lexsort((closed, codes))
    codes, closed = codes[order], closed[order]
    if ((np.diff(codes) == 0) & (np.diff(closed.asi8) == 0)).any():
        raise ValueError("Each series can have one bar per time")

    counted = isinstance(holding, numbers.Integral)
    deadline = entered if counted else entered + pd.Timedelta(holding)
    # One sorted key per series and time finds every trade in one search.
    clock = np.unique(
        np.concatenate([closed.asi8, entered.asi8, deadline.asi8])
    )
    keys = codes * len(clock) + np.searchsorted(clock, closed.asi8)

    def find(times: pd.DatetimeIndex, side: str) -> np.ndarray:
        places = series * len(clock) + np.searchsorted(clock, times.asi8)
        return np.searchsorted(keys, places, side)

    first = find(entered, "right")
    finish = np.searchsorted(codes, series, "right")
    end = first + holding if counted else find(deadline, "left")
    return _Matches(
        bars=bars.iloc[order],
        closed=closed,
        first=first,
        end=np.minimum(end, finish),
        # A time limit passes once a bar closes at or after it.
        expired=end <= finish if counted else end < finish,
        deadline=None if counted else deadline,
        priced=find(entered, "left") < first,
    )


def label_events(
    events: pd.DataFrame,
    bars: pd.DataFrame,
    *,
    holding: int | datetime.timedelta,
    profit: float | None = None,
    stop: float | None = None,
) -> pd.DataFrame:
    """Labels every trade by the first exit it reaches.

    Each trade ends at its profit target, its stop or its time limit. This
    applies the rules of apply_triple_barrier to many series at once. With
    open prices, a bar that opens past a barrier fills at the open.

    Args:
        events: Trades with unique_id and ds, the closing time of the last
            bar before entry. Optional columns are side (1 or -1, default
            1), price (default the close at ds), profit and stop.
        bars: Price bars with unique_id, ds, high, low and close, and an
            optional open. Times mark each bar's close.
        holding: Longest holding time in bars or elapsed time.
        profit: Profit target as a fraction of the entry price.
        stop: Stop distance as a fraction of the entry price.

    Returns:
        The events in their original order with entry_price, label (1, -1 or
        0), barrier (pt, sl, vertical or open), exit_at, exit_price, return,
        bars held and double_touch. A trade still open when its bars end has
        no label, exit or return. A bar that touches both barriers counts
        as a loss.

    Raises:
        ValueError: Missing columns, invalid prices or sides, repeated bars,
            an unknown series or an entry time without a close.
    """
    for frame, names in (
        (events, _KEYS),
        (bars, [*_KEYS, "high", "low", "close"]),
    ):
        missing = [name for name in names if name not in frame]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
    counted = isinstance(holding, numbers.Integral)
    if isinstance(holding, (bool, np.timedelta64)) or not (
        holding > (0 if counted else datetime.timedelta())
    ):
        raise ValueError("Expected a positive holding time")
    match = _match(events, bars, holding)
    prices = _prices(match.bars)

    side = np.ones(len(events))
    if "side" in events:
        side = pd.to_numeric(events["side"]).to_numpy(float, na_value=np.nan)
    if not np.isin(side, (-1, 1)).all():
        raise ValueError("Expected side 1 or -1")
    if "price" in events:
        entry = _numbers(events, "price", None)
    elif match.priced.all():
        entry = prices["close"][match.first - 1]
        if not (entry > 0).all():
            raise ValueError("Expected positive entry prices")
    else:
        raise ValueError("Add a price column or a bar closing at each ds")
    target = entry * (1 + side * _numbers(events, "profit", profit))
    floor = entry * (1 - side * _numbers(events, "stop", stop))
    label, fill, last, both = _walk(
        side, (target, floor), (match.first, match.end), prices
    )

    timed = (label == 0) & match.expired
    held = match.end > match.first
    last = np.where(label == 0, match.end - 1, last)
    fill[timed] = np.where(held, prices["close"][last], entry)[timed]
    exits = match.closed[last]
    if match.deadline is not None:
        exits = exits.where(~timed, match.deadline)
    exits = exits.where((label != 0) | timed)
    zone = pd.DatetimeIndex(events["ds"]).tz
    results = {
        "entry_price": entry,
        "label": pd.Series(label, events.index, "Int8").where(
            (label != 0) | timed
        ),
        "barrier": np.select(
            [label == 1, label == -1, timed], ["pt", "sl", "vertical"], "open"
        ),
        "exit_at": exits if zone is None else exits.tz_convert(zone),
        "exit_price": fill,
        "return": side * (fill - entry) / entry,
        "bars": last + 1 - match.first,
        "double_touch": both,
    }
    return events.assign(**results)
