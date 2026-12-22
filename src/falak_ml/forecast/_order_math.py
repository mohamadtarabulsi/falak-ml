# SPDX-License-Identifier: SUL-1.0
"""Turn possible demand into an order for each item.

An order placed now arrives after the lead time and has to last until the next
one can arrive. Whatever it brings, sales that the shelf cannot serve before it
arrives are lost. On every demand path the order therefore needs as many units
as would be missing between the two deliveries without it. The best quantity is
a quantile of that number: the share of paths to cover is the service level, or
the cost of a missing unit divided by the sum of both costs (the newsvendor
rule).
"""

import dataclasses

import numpy as np

_STEPS = 40


@dataclasses.dataclass(frozen=True, eq=False)
class Outlook:
    """What happens on each demand path if nothing is ordered now.

    Attributes:
        need: Units missing between the next two deliveries, sorted by size.
        arrival: Units left on the shelf when the order arrives.
        sells: Units that sell within the shelf life after the arrival.
        early: Share of paths that run out before the order arrives.
        empty: Periods until the shelf is empty, without any order.
        wanted: Average demand between the two deliveries.
    """

    need: np.ndarray
    arrival: np.ndarray
    sells: np.ndarray
    early: np.ndarray
    empty: np.ndarray
    wanted: np.ndarray


@dataclasses.dataclass(frozen=True, eq=False)
class Schedule:
    """Forecast periods in which each path sees the next two deliveries.

    Attributes:
        arrive: Period in which an order placed now arrives.
        until: Period in which the next order would arrive.
        life: Periods a unit can be sold after it arrived, per item.
    """

    arrive: np.ndarray
    until: np.ndarray
    life: np.ndarray


def look_ahead(
    daily: np.ndarray,
    stock: np.ndarray,
    incoming: np.ndarray,
    schedule: Schedule,
) -> Outlook:
    """Plays every demand path without a new order.

    Args:
        daily: Demand per item, path and period.
        stock: Units on hand per item at the start of the first period.
        incoming: Units per item and period that are already on their way.
        schedule: Arrival of this order and the next one.

    Returns:
        The outcome of each path.
    """
    shape = daily.shape[:2]
    left = np.repeat(np.asarray(stock, dtype=float)[:, None], shape[1], axis=1)
    arrival, need, wanted = np.zeros((3, *shape))
    early, empty = np.zeros(shape, dtype=bool), np.full(shape, np.inf)
    for step in range(daily.shape[2]):
        left += incoming[:, None, step]
        arrival = np.where(schedule.arrive == step, left, arrival)
        asked = daily[:, :, step]
        missing = np.maximum(asked - left, 0)
        out = missing > 0
        inside = (schedule.arrive <= step) & (step < schedule.until)
        need += missing * inside
        wanted += asked * inside
        early |= out & (step < schedule.arrive)
        with np.errstate(divide="ignore", invalid="ignore"):
            when = step + left / asked
        empty = np.where(out & np.isinf(empty), when, empty)
        left = np.maximum(left - asked, 0)
    rate = np.maximum(daily.mean(axis=(1, 2)), 0)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        later = daily.shape[2] + np.where(left > 0, left / rate, 0.0)
    return Outlook(
        np.sort(need, axis=1),
        arrival,
        _within_life(daily, schedule, rate),
        early.mean(axis=1),
        np.where(np.isinf(empty), later, empty),
        wanted.mean(axis=1),
    )


def _within_life(daily, schedule, rate) -> np.ndarray:
    """Returns the demand of each path before the order expires.

    Days after the forecast horizon count with the average demand.
    """
    if not np.isfinite(schedule.life).any():
        return np.full(daily.shape[:2], np.inf)
    horizon = daily.shape[2]
    total = np.concatenate(
        [np.zeros((*daily.shape[:2], 1)), np.cumsum(daily, axis=2)], axis=2
    )
    end = schedule.arrive + schedule.life[:, None]
    last = np.minimum(end, horizon).astype(int)
    first = np.minimum(schedule.arrive, horizon).astype(int)
    known = np.take_along_axis(total, last[:, :, None], 2)
    known = known - np.take_along_axis(total, first[:, :, None], 2)
    beyond = np.maximum(end - horizon, 0)
    # An item without any demand sells nothing, however long it keeps.
    more = np.zeros(beyond.shape)
    np.multiply(beyond, rate, out=more, where=rate > 0)
    return known[:, :, 0] + more


@dataclasses.dataclass(frozen=True, eq=False)
class Limits:
    """What each item costs and which quantities can be ordered.

    Attributes:
        shortage: Cost of a missing unit.
        surplus: Cost of a unit left over when the next delivery arrives.
        pack: Units per pack, or zero for any quantity.
        least: Smallest order.
        most: Most units to hold when the order arrives.
        price: Money per unit.
        room: Space per unit.
        budget: Money for all items together.
        space: Space for all items together.
        by_cost: Whether costs decide, or a service level.
    """

    shortage: np.ndarray
    surplus: np.ndarray
    pack: np.ndarray
    least: np.ndarray
    most: np.ndarray
    price: np.ndarray
    room: np.ndarray
    budget: float
    space: float
    by_cost: bool

    @property
    def level(self) -> np.ndarray:
        """Returns the share of paths that an order should cover."""
        return self.shortage / (self.shortage + self.surplus)

    def fits(self, quantity: np.ndarray) -> bool:
        """Tells whether an order stays within the money and the space."""
        return quantity @ self.price <= self.budget * (
            1 + 1e-9
        ) and quantity @ self.room <= self.space * (1 + 1e-9)

    @property
    def weight(self) -> np.ndarray:
        """Returns how much of the scarcer limit one unit takes."""
        weight = np.zeros(len(self.price))
        if np.isfinite(self.budget):
            weight += self.price / max(self.budget, 1e-12)
        if np.isfinite(self.space):
            weight += self.room / max(self.space, 1e-12)
        return weight


def packs(units: np.ndarray, pack: np.ndarray, up: bool = True) -> np.ndarray:
    """Rounds to whole packs, forgiving tiny errors.

    Args:
        units: Wanted units per item.
        pack: Units per pack, or zero to keep the exact number.
        up: Whether to round up or down.

    Returns:
        Units that fill whole packs.
    """
    size = np.where(pack > 0, pack, 1.0)
    count = units / size
    whole = np.ceil(count - 1e-9) if up else np.floor(count + 1e-9)
    return np.where(pack > 0, whole * size, units)


def expected_cost(
    need: np.ndarray, quantity: np.ndarray, limits: Limits
) -> np.ndarray:
    """Returns the average cost per item until the next delivery."""
    gap = need - quantity[:, None]
    missing = np.maximum(gap, 0).mean(axis=1)
    extra = np.maximum(-gap, 0).mean(axis=1)
    return limits.shortage * missing + limits.surplus * extra


def _at(need: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Returns the units that cover the wanted share of paths."""
    count = need.shape[1]
    place = np.ceil(np.clip(level, 0, 1) * (count + 1) - 1e-9).astype(int)
    rows = np.arange(len(need))
    found = need[rows, np.clip(place, 1, count) - 1]
    return np.where(place > 0, found, 0.0)


def _orderable(need, level, limits: Limits) -> np.ndarray:
    """Rounds the wanted units to a quantity the supplier accepts."""
    wanted = _at(need, level)
    smallest = np.maximum(packs(limits.least, limits.pack), limits.pack)
    upper = np.where(
        wanted > 0, np.maximum(packs(wanted, limits.pack), smallest), 0.0
    )
    if not limits.by_cost:
        return upper
    lower = packs(wanted, limits.pack, up=False)
    lower = np.where(lower < smallest, 0.0, lower)
    # Without this rule, an item with large packs would never come back.
    needed = (lower == 0) & (np.median(need, axis=1) > 0)
    cheaper = expected_cost(need, lower, limits) <= expected_cost(
        need, upper, limits
    )
    return np.where(cheaper & ~needed, lower, upper)


def _capped(quantity, outlook: Outlook, limits: Limits):
    """Cuts orders that would not fit the shelf or not sell in time."""
    room = limits.most - outlook.arrival.mean(axis=1)
    fresh = np.median(outlook.sells - outlook.arrival, axis=1)
    reason = np.full(len(quantity), "", dtype=object)
    for name, top in (("maximum stock", room), ("shelf life", fresh)):
        top = packs(np.maximum(top, 0), limits.pack, up=False)
        top = np.where(top < limits.least, 0.0, top)
        cut = quantity > top
        quantity = np.where(cut, top, quantity)
        reason[cut] = name
    return quantity, reason


def _free(quantity: np.ndarray, item: int, limits: Limits) -> float:
    """Returns how many more units of one item the common limits allow."""
    free = np.inf
    for each, total in (
        (limits.price, limits.budget),
        (limits.room, limits.space),
    ):
        if each[item] > 0:
            free = min(free, (total - quantity @ each) / each[item])
    return max(free, 0.0)


def _filled(few: np.ndarray, many: np.ndarray, limits: Limits):
    """Spends the rest of a common limit on the items next in line.

    Args:
        few: Orders that fit.
        many: Orders at a slightly lower price for the limit, which do not.
        limits: Packs, smallest orders and common limits.

    Returns:
        Orders between the two that fit.
    """
    result = few.copy()
    for item in np.flatnonzero(many > few):
        units = result[item] + _free(result, item, limits)
        units = min(units, many[item])
        units = packs(np.array([units]), limits.pack[[item]], up=False)[0]
        if units >= max(limits.least[item], result[item]):
            result[item] = units
    return result


def _shared(outlook: Outlook, level, limits: Limits):
    """Lowers all levels together until the orders fit the common limits.

    Taking a little less of every item by its cost per unit of the limit is
    the optimum for one limit (a Lagrange multiplier), and close to it for
    two.
    """
    weight = limits.weight
    if limits.by_cost:
        weight = weight / (limits.shortage + limits.surplus)

    def at(price):
        units = _orderable(outlook.need, level - price * weight, limits)
        return _capped(units, outlook, limits)[0]

    # At the highest price for the limit, nothing is ordered at all.
    low, high = 0.0, float(np.max(level[weight > 0] / weight[weight > 0]))
    for _ in range(_STEPS):
        middle = (low + high) / 2
        fits = limits.fits(at(middle))
        low, high = (low, middle) if fits else (middle, high)
    return _filled(at(high), at(low), limits)


def decide(
    outlook: Outlook, limits: Limits, level: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Chooses the units to order.

    Args:
        outlook: What happens without an order.
        limits: Costs, packs and limits.
        level: Share of paths to cover per item.

    Returns:
        Units per item, and the limit that lowered them, if any.
    """
    quantity, reason = _capped(
        _orderable(outlook.need, level, limits), outlook, limits
    )
    if limits.fits(quantity):
        return quantity, reason
    shared = _shared(outlook, level, limits)
    name = "budget" if np.isfinite(limits.budget) else "space"
    reason[shared < quantity] = name
    return shared, reason
