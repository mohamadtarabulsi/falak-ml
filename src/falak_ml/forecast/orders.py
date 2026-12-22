# SPDX-License-Identifier: SUL-1.0
"""Decide how much of each item to order, and when."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _order_inputs as order_inputs
from falak_ml.forecast import _order_math as order_math
from falak_ml.forecast import _order_names as order_names
from falak_ml.forecast import _order_policy as order_policy
from falak_ml.forecast import _order_replay as order_replay
from falak_ml.forecast import _order_report as order_report
from falak_ml.forecast import _order_score as order_score
from falak_ml.forecast import _order_sources as order_sources
from falak_ml.forecast.autopilot import AutoResult
from falak_ml.forecast.data import DataSource

_Setting = float | str | abc.Mapping | None
_PATHS = 300
_SERVICE = 0.95


@dataclasses.dataclass(frozen=True, eq=False)
class OrderPlan:
    """What to order today, item by item.

    Attributes:
        table: One row per item, the most urgent first. See docs/order-plan.md
            for the columns.
        replay: Results of the plan and of a simple rule on later past dates,
            or None without a replay.
        level: Share of cases in which each order should last until the next
            delivery.
        notes: Sentences on anything that was assumed.
    """

    table: pd.DataFrame
    replay: pd.DataFrame | None
    level: pd.Series
    notes: tuple[str, ...]
    _text: str = dataclasses.field(repr=False)

    def report(self) -> str:
        """Explains the plan in plain sentences."""
        return self._text

    def __str__(self):
        return self.report()


def _costs(items, service_level, shortage_cost, surplus_cost):
    """Returns the cost per missing and left-over unit, and if they are given.

    A service level is the same as a cost ratio: 95% means that a missing unit
    counts as much as 19 left-over ones.
    """
    named = ("shortage_cost", "surplus_cost")
    by_cost = any(
        value is not None or name in items.table
        for value, name in zip((shortage_cost, surplus_cost), named)
    )
    if by_cost:
        if service_level is not None or "service_level" in items.table:
            raise ValueError("Pass a service level or costs, not both")
        shortage = items.numbers(shortage_cost, named[0])
        surplus = items.numbers(surplus_cost, named[1])
        if not ((shortage > 0) & (surplus > 0)).all():
            raise ValueError("Costs must be above zero")
        return shortage, surplus, True
    level = items.numbers(service_level, "service_level", _SERVICE)
    if not ((level > 0) & (level < 1)).all():
        raise ValueError("service_level must be between 0 and 1, such as 0.95")
    return level / (1 - level), np.ones(len(items)), False


def _common(items, limit, value, name, what):
    """Reads a limit for all items together and what each unit takes of it."""
    if limit is None:
        return np.inf, np.zeros(len(items))
    if not limit >= 0:
        raise ValueError(f"{what} must be a number of at least zero")
    return float(limit), items.numbers(value, name)


def order_plan(
    demand,
    stock: DataSource | abc.Mapping | float,
    *,
    lead_time: _Setting | abc.Sequence[float] | DataSource = None,
    review_every: float = 7,
    on_order: DataSource | None = None,
    service_level: _Setting = None,
    shortage_cost: _Setting = None,
    surplus_cost: _Setting = None,
    pack_size: _Setting = None,
    minimum_order: _Setting = None,
    maximum_stock: _Setting = None,
    shelf_life: _Setting = None,
    budget: float | None = None,
    unit_cost: _Setting = None,
    space: float | None = None,
    unit_size: _Setting = None,
    future: DataSource | None = None,
    model: str | None = None,
    replay: int | None = None,
) -> OrderPlan:
    """Turns a demand forecast into an order for each item.

    An order placed now arrives after the lead time and must last until the
    next one can arrive. Demand over that time is drawn from whole vectors of
    past forecast errors, so a week that starts high also ends high.

    Args:
        demand: Result of forecast.auto, a fitted Predictor, a Run from
            forecast.run, or sample paths with unique_id, ds, sample and
            prediction. It must reach the delivery after the next one.
        stock: Units on hand at the start of the first forecast period, as a
            table with unique_id and on_hand, a mapping from item to units, or
            one number for a single item. Further columns named like the
            settings below are used without asking. After forecast.auto, the
            items are named by the same columns as in the sales.
        lead_time: Days from order to delivery. A number, a column of the
            stock table, or lead times seen in the past: a list for all items,
            or a table with unique_id and lead_time, or ordered and received.
        review_every: Days until the next chance to order.
        on_order: Deliveries on their way, with unique_id, ds for the day of
            arrival and quantity.
        service_level: Chance that an order lasts until the next delivery. 0.95
            by default, unless costs are given.
        shortage_cost: Cost of a unit that a customer wanted and did not get.
        surplus_cost: Cost of a unit left over when the next delivery arrives.
        pack_size: Units per pack. Whole units by default if sales are whole.
        minimum_order: Smallest quantity per item.
        maximum_stock: Most units to hold right after the delivery.
        shelf_life: Days that a delivered unit can be sold.
        budget: Most money to spend on all items together. Needs unit_cost.
        unit_cost: Price per unit.
        space: Most space for all orders together. Needs unit_size.
        unit_size: Space per unit.
        future: Known inputs for a Predictor that uses them.
        model: Model to use. A Predictor uses its ensemble by default.
        replay: Past order dates to test the plan on. The earlier half tunes
            how safe to be and the later half compares the plan with keeping a
            fixed number of days of average sales.

    Returns:
        The quantity per item with the chance of running out, and the replay.

    Raises:
        ValueError: If the forecast is too short, the stock of an item is
            missing or a setting is not a number.
    """
    names = None
    if isinstance(demand, AutoResult):
        names = demand.prepared.names
        future = demand.prepared.future if future is None else future
        demand = demand.predictor
        stock = order_names.stock(stock, names)
        lead_time = order_names.lead_time(lead_time, names)
        if on_order is not None:
            on_order = order_names.deliveries(on_order, names)
    source = order_sources.read(demand, future, model, review_every, replay)
    ids = source.demand.ids
    items = order_inputs.Items.read(stock, ids)
    shortage, surplus, by_cost = _costs(
        items, service_level, shortage_cost, surplus_cost
    )
    budget, price = _common(items, budget, unit_cost, "unit_cost", "budget")
    space, room = _common(items, space, unit_size, "unit_size", "space")
    whole = 1.0 if source.demand.whole else 0.0
    limits = order_math.Limits(
        shortage,
        surplus,
        items.numbers(pack_size, "pack_size", whole),
        items.numbers(minimum_order, "minimum_order", 0.0),
        items.numbers(maximum_stock, "maximum_stock", np.inf),
        price,
        room,
        budget,
        space,
        by_cost,
    )
    if not 0 < review_every < np.inf:
        raise ValueError("review_every must be above zero days")
    policy = order_policy.Policy(
        order_inputs.LeadTimes.read(lead_time, items),
        float(review_every),
        items.numbers(shelf_life, "shelf_life", np.inf),
        limits,
    )
    policy.check(source.demand.edges)
    tested = None
    if source.past is not None:
        tested = order_score.test(
            order_replay.Replay(source.past, policy), policy
        )
        policy = dataclasses.replace(policy, safety=tested.safety)
    incoming = order_inputs.deliveries(on_order, items, source.demand.dates)
    outlook = policy.outlook(source.demand, items.stock(), incoming, _PATHS)
    table = order_report.table(
        source.demand, items.stock(), incoming, policy, outlook
    )
    notes = order_report.notes(policy, source, items, tested)
    replayed = None if tested is None else tested.table
    return OrderPlan(
        table if names is None else names.restore(table),
        replayed,
        pd.Series(policy.level, ids, name="level"),
        notes,
        order_report.explain(table, replayed, notes),
    )
