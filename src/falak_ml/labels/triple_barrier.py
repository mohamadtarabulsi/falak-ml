# SPDX-License-Identifier: SUL-1.0
"""López de Prado's triple-barrier labels with closing timestamps."""

import collections.abc
import dataclasses
import datetime
import decimal


def _positive(value: decimal.Decimal) -> None:
    if (
        not isinstance(value, decimal.Decimal)
        or not value.is_finite()
        or value <= 0
    ):
        raise ValueError("Expected a finite, positive Decimal")


@dataclasses.dataclass(frozen=True)
class TripleBarrierConfig:
    """Specifies the three exit boundaries.

    Attributes:
        pt_pct: Profit target as a positive fraction of the entry price.
        sl_pct: Stop distance as a positive fraction of the entry price.
        vertical: Maximum elapsed holding time.

    Raises:
        ValueError: A distance is not a finite, positive Decimal or the
            holding time is nonpositive.
    """

    pt_pct: decimal.Decimal
    sl_pct: decimal.Decimal
    vertical: datetime.timedelta

    def __post_init__(self) -> None:
        _positive(self.pt_pct)
        _positive(self.sl_pct)
        if self.vertical <= datetime.timedelta():
            raise ValueError("The time limit must be positive")


@dataclasses.dataclass(frozen=True)
class Bar:
    """A price bar timestamped at its close.

    Attributes:
        timestamp: The instant at which all three prices became observable.
        high: Highest observed price.
        low: Lowest observed price.
        close: Final observed price.
        open: First traded price. Without it, gaps past a barrier fill at
            the barrier, which understates losses.

    Raises:
        ValueError: Prices are not finite Decimals or the open or close
            falls outside the bar's range.
    """

    timestamp: datetime.datetime
    high: decimal.Decimal
    low: decimal.Decimal
    close: decimal.Decimal
    open: decimal.Decimal | None = None

    def __post_init__(self) -> None:
        first = self.close if self.open is None else self.open
        for price in (self.high, self.low, self.close, first):
            if not isinstance(price, decimal.Decimal) or not price.is_finite():
                raise ValueError("Bar prices must be finite Decimals")
        if not self.low <= self.close <= self.high:
            raise ValueError("Bar prices must satisfy low <= close <= high")
        if not self.low <= first <= self.high:
            raise ValueError("Bar prices must satisfy low <= open <= high")


@dataclasses.dataclass(frozen=True)
class BarrierLabels:
    """The first barrier reached by an event.

    Attributes:
        label: 1 for profit, -1 for loss, 0 for expiration.
        hit_barrier: One of pt, sl and vertical.
        hit_at: Close time or time limit, in UTC for aware timestamps.
        realized_return: Signed fractional change with a fill at the price
            barrier, at the open if the bar opened past it, or at the last
            eligible close on expiry.
        bars_to_hit: Post-entry bars inspected, including any bar used only
            to confirm expiration.
        double_touch: Whether a single bar reached both price barriers.
    """

    label: int
    hit_barrier: str
    hit_at: datetime.datetime
    realized_return: decimal.Decimal
    bars_to_hit: int
    double_touch: bool = False


_Resolver = collections.abc.Callable[[Bar], int]


def _instant(timestamp: datetime.datetime) -> datetime.datetime:
    # Local arithmetic can erase the repeated hour when clocks go back.
    if timestamp.utcoffset() is None:
        return timestamp.replace(tzinfo=None)
    return timestamp.astimezone(datetime.UTC)


def _opening_label(
    bar: Bar, sign: int, target: decimal.Decimal, stop: decimal.Decimal
) -> int:
    """Returns the verdict of a bar that opened past a barrier."""
    if bar.open is None:
        return 0
    return int(sign * (bar.open - target) >= 0) - int(
        sign * (bar.open - stop) <= 0
    )


def _price_label(
    bar: Bar,
    sign: int,
    target: decimal.Decimal,
    stop: decimal.Decimal,
    resolver: _Resolver | None,
) -> tuple[int, bool]:
    """Returns the signed price verdict and whether both barriers were hit."""
    profit = bar.high >= target if sign == 1 else bar.low <= target
    loss = bar.low <= stop if sign == 1 else bar.high >= stop
    if profit and loss:
        # Extremes alone cannot establish the order of the two touches.
        verdict = -1 if resolver is None else resolver(bar)
        if (
            isinstance(verdict, bool)
            or not isinstance(verdict, int)
            or verdict not in (-1, 1)
        ):
            raise ValueError("A double touch requires a verdict of -1 or 1")
        return verdict, True
    return int(profit) - int(loss), False


def apply_triple_barrier(
    *,
    entry_price: decimal.Decimal,
    direction: str,
    entry_at: datetime.datetime,
    bars: collections.abc.Sequence[Bar],
    config: TripleBarrierConfig,
    double_touch_resolver: _Resolver | None = None,
) -> BarrierLabels | None:
    """Labels an event from bars strictly between entry and expiration.

    Align entry to a bar boundary. A bar closing at entry contains pre-entry
    prices. A bar closing at or after expiration establishes that the deadline
    passed, but cannot supply a price. Expiration uses the previous close or,
    with no intervening close, the entry price. A bar that opens past a
    barrier fills at its open. Only the bars through the first exit are
    inspected.

    Args:
        entry_price: Positive price at entry.
        direction: LONG or SHORT.
        entry_at: Timestamp of entry. Aware times are converted to UTC.
        bars: Bars in strictly increasing close order. Use aware timestamps
            throughout, or naive times throughout on a fixed clock.
        config: Barrier widths and time limit.
        double_touch_resolver: Returns 1 if profit came first in a tied bar,
            or -1 for loss. Defaults to a loss.

    Returns:
        A price touch at the bar close, or expiration at the deadline.
        Returns None if the available history ends before either event.

    Raises:
        ValueError: Invalid price, direction, bar order or tie verdict, or
            a mixture of aware and naive times.
    """
    _positive(entry_price)
    if direction not in ("LONG", "SHORT"):
        raise ValueError("Expected direction LONG or SHORT")
    sign = 1 if direction == "LONG" else -1
    target = entry_price * (1 + sign * config.pt_pct)
    stop = entry_price * (1 - sign * config.sl_pct)
    entry_at = _instant(entry_at)
    deadline = entry_at + config.vertical
    previous_close = entry_price
    count = 0
    previous_time: datetime.datetime | None = None
    for bar in bars:
        closing = _instant(bar.timestamp)
        if closing.tzinfo is not entry_at.tzinfo:
            raise ValueError("Cannot mix aware and naive timestamps")
        if previous_time is not None and closing <= previous_time:
            raise ValueError("Bar times must increase strictly")
        previous_time = closing
        if closing <= entry_at:
            continue
        count += 1
        if closing >= deadline:
            change = sign * (previous_close - entry_price) / entry_price
            return BarrierLabels(0, "vertical", deadline, change, count)
        previous_close = bar.close
        label = _opening_label(bar, sign, target, stop)
        if label:
            barrier = "pt" if label == 1 else "sl"
            change = sign * (bar.open - entry_price) / entry_price
            return BarrierLabels(label, barrier, closing, change, count)
        label, tied = _price_label(
            bar, sign, target, stop, double_touch_resolver
        )
        if label:
            barrier = "pt" if label == 1 else "sl"
            change = config.pt_pct if label == 1 else -config.sl_pct
            return BarrierLabels(label, barrier, closing, change, count, tied)
    return None
