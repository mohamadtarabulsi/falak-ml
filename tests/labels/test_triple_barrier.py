# SPDX-License-Identifier: SUL-1.0
"""Boundary and first-touch tests on artificial closing prices."""

import dataclasses
import datetime
import decimal
import zoneinfo

import pytest

from falak_ml.labels import triple_barrier

_START = datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC)
_DAY = datetime.timedelta(days=1)
_CONFIG = triple_barrier.TripleBarrierConfig(
    decimal.Decimal(".10"), decimal.Decimal(".05"), 3 * _DAY
)


def _bar(day: int, high: int, low: int, close: int = 100) -> triple_barrier.Bar:
    """Builds a bar closing the given number of days after entry."""
    return triple_barrier.Bar(
        _START + day * _DAY,
        decimal.Decimal(high),
        decimal.Decimal(low),
        decimal.Decimal(close),
    )


def _label(
    *bars: triple_barrier.Bar, direction: str = "LONG", **kwargs
) -> triple_barrier.BarrierLabels | None:
    """Labels a position opened at 100 with the standard test barriers."""
    return triple_barrier.apply_triple_barrier(
        entry_price=decimal.Decimal("100"),
        direction=direction,
        entry_at=_START,
        bars=bars,
        config=_CONFIG,
        **kwargs,
    )


@pytest.mark.parametrize(
    "direction,high,low,label",
    (
        ("LONG", 110, 99, 1),
        ("LONG", 101, 95, -1),
        ("SHORT", 101, 90, 1),
        ("SHORT", 105, 99, -1),
    ),
)
def test_first_touch(direction: str, high: int, low: int, label: int) -> None:
    """Checks that touching either barrier ends the position immediately.

    Args:
        direction: Side of the position.
        high: Highest price of the first eligible bar.
        low: Lowest price of the first eligible bar.
        label: Expected signed outcome of that bar.
    """
    result = _label(_bar(1, high, low), _bar(2, 130, 70), direction=direction)
    assert result == triple_barrier.BarrierLabels(
        label,
        "pt" if label == 1 else "sl",
        _START + _DAY,
        decimal.Decimal(".10" if label == 1 else "-.05"),
        1,
    )


def test_double_touch() -> None:
    """The default is conservative and a resolver can override it."""
    tied = _bar(1, 114, 87)
    assert _label(tied).label == -1
    result = _label(tied, double_touch_resolver=lambda bar: 1)
    assert result.double_touch
    assert result.label == 1
    for invalid in (0, True, 2):
        with pytest.raises(ValueError):
            _label(tied, double_touch_resolver=lambda bar, x=invalid: x)


@pytest.mark.parametrize(
    "direction,opening,label,change",
    (
        ("LONG", 80, -1, "-.2"),
        ("LONG", 120, 1, ".2"),
        ("SHORT", 120, -1, "-.2"),
        ("SHORT", 80, 1, ".2"),
        ("LONG", 95, -1, "-.05"),
    ),
)
def test_gaps_fill_at_the_open(
    direction: str, opening: int, label: int, change: str
) -> None:
    """Checks that a bar opening past a barrier cannot fill at the barrier.

    Args:
        direction: Side of the position.
        opening: First price of the bar, which later spans both barriers.
        label: Expected signed outcome.
        change: Expected signed return.
    """
    bar = dataclasses.replace(_bar(1, 130, 70), open=decimal.Decimal(opening))
    result = _label(bar, direction=direction)
    assert result.label == label
    assert result.hit_barrier == ("pt" if label == 1 else "sl")
    assert result.realized_return == decimal.Decimal(change)
    assert not result.double_touch


def test_open_between_barriers_changes_nothing() -> None:
    """An open inside the barriers leaves the first touch unchanged."""
    bar = _bar(1, 101, 95)
    assert _label(bar) == _label(
        dataclasses.replace(bar, open=decimal.Decimal(100))
    )
    with pytest.raises(ValueError, match="open"):
        dataclasses.replace(bar, open=decimal.Decimal(102))


def test_close_at_entry_is_ineligible() -> None:
    """The high and low of a bar closing at entry predate the position."""
    result = _label(_bar(-1, 130, 70), _bar(0, 120, 80), _bar(1, 110, 99))
    assert result.label == 1
    assert result.hit_at == _START + _DAY
    assert result.bars_to_hit == 1


@pytest.mark.parametrize("day", (3, 5))
def test_vertical_uses_only_pre_deadline_prices(day: int) -> None:
    """Checks that expiration uses the last price before the deadline.

    Args:
        day: Closing day of a bar ending at or after the deadline.
    """
    result = _label(
        _bar(1, 103, 97, 102), _bar(day, 130, 70, 130), direction="SHORT"
    )
    assert result == triple_barrier.BarrierLabels(
        0, "vertical", _START + 3 * _DAY, decimal.Decimal("-.02"), 2
    )
    assert _label(_bar(day, 120, 90, 120)).realized_return == 0


def test_incomplete_window() -> None:
    """A missing end of history cannot be interpreted as an expiry."""
    assert _label() is None
    assert _label(_bar(1, 104, 96)) is None
    assert _label(_bar(0, 120, 80)) is None


def test_invalid_input() -> None:
    """Invalid directions, prices, widths and timestamp order are rejected."""
    with pytest.raises(ValueError):
        _label(direction="unknown")
    with pytest.raises(ValueError):
        _bar(1, 90, 80)
    for price in (100.0, decimal.Decimal("NaN")):
        with pytest.raises(ValueError, match="finite Decimals"):
            triple_barrier.Bar(_START, price, price, price)
    with pytest.raises(ValueError):
        _label(_bar(2, 104, 96), _bar(1, 104, 96))
    with pytest.raises(ValueError):
        triple_barrier.TripleBarrierConfig(
            decimal.Decimal("NaN"), _CONFIG.sl_pct, _DAY
        )


@pytest.mark.parametrize(
    "month,day,entry_hour,bar_hour,fold,expected,utc_hour,utc_minute",
    (
        (11, 2, 0, 1, 1, "vertical", 5, 15),
        (11, 2, 1, 1, 1, "pt", 6, 5),
        (3, 9, 1, 3, 0, "pt", 7, 5),
    ),
)
def test_elapsed_time_across_clock_changes(
    month: int,
    day: int,
    entry_hour: int,
    bar_hour: int,
    fold: int,
    expected: str,
    utc_hour: int,
    utc_minute: int,
) -> None:
    """Checks the elapsed holding time across daylight saving transitions.

    Args:
        month: Month of the local clock change in 2025.
        day: Day of the clock change.
        entry_hour: Local entry hour, at 45 minutes past the hour.
        bar_hour: Local bar closing hour, at five minutes past the hour.
        fold: Selects the second occurrence of a repeated hour when set.
        expected: Barrier that should end the position.
        utc_hour: Expected UTC exit hour.
        utc_minute: Expected UTC exit minute.
    """
    zone = zoneinfo.ZoneInfo("America/New_York")
    entry = datetime.datetime(2025, month, day, entry_hour, 45, tzinfo=zone)
    closing = datetime.datetime(
        2025, month, day, bar_hour, 5, tzinfo=zone, fold=fold
    )
    price = decimal.Decimal(100)
    profit = triple_barrier.Bar(closing, decimal.Decimal(110), price, price)
    result = triple_barrier.apply_triple_barrier(
        entry_price=price,
        direction="LONG",
        entry_at=entry,
        bars=[profit],
        config=triple_barrier.TripleBarrierConfig(
            _CONFIG.pt_pct, _CONFIG.sl_pct, datetime.timedelta(minutes=30)
        ),
    )
    assert result.hit_barrier == expected
    assert result.hit_at == datetime.datetime(
        2025, month, day, utc_hour, utc_minute, tzinfo=datetime.UTC
    )


def test_naive_timestamps_require_a_consistent_clock() -> None:
    """Naive times remain naive and cannot mix with aware timestamps."""
    entry = _START.replace(tzinfo=None)
    price = decimal.Decimal(100)
    bar = triple_barrier.Bar(entry + _DAY, decimal.Decimal(110), price, price)
    with pytest.raises(ValueError, match="aware and naive"):
        _label(bar)
    result = triple_barrier.apply_triple_barrier(
        entry_price=price,
        direction="LONG",
        entry_at=entry,
        bars=[bar],
        config=_CONFIG,
    )
    assert result.hit_at == entry + _DAY
