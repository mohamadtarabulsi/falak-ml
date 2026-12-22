# SPDX-License-Identifier: SUL-1.0
"""Play ordering rules on past dates with what was known then."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _demand_paths
from falak_ml.forecast import _order_policy as order_policy
from falak_ml.forecast import _order_shelf as order_shelf

# Shifts of the wanted level that are tried, in log odds.
_SAFETY = (0.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5)
# Stock that the simple rule keeps, relative to the time an order must last.
_COVERS = (0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0)
_MONTH = 28.0
_QUARTER = 91.0
_PATHS = 100


@dataclasses.dataclass(frozen=True, eq=False)
class Past:
    """Past forecasts and outcomes on a shared calendar.

    Attributes:
        rows: Forecasts of one model with actual and available_at.
        ids: Items in the order of all arrays.
        dates: Every period with a known outcome.
        demand: Outcome per item and period.
        origins: Forecast dates, one per chance to order.
        horizon: Periods per forecast.
    """

    rows: pd.DataFrame
    ids: pd.Index
    dates: pd.Index
    demand: np.ndarray
    origins: pd.Index
    horizon: int

    @classmethod
    def read(cls, rows, history, ids: pd.Index, horizon: int) -> "Past":
        """Arranges forecasts and the observed history.

        A period without a known outcome repeats the last known one.
        """
        table = history.pivot(index="ds", columns="unique_id", values="y")
        table = table.reindex(columns=ids).sort_index()
        demand = table.ffill().bfill().fillna(0).to_numpy(dtype=float).T
        origins = pd.Index(rows["origin"].unique()).sort_values()
        return cls(
            rows, ids, table.index, np.maximum(demand, 0), origins, horizon
        )

    def edges(self, place: int) -> pd.Index:
        """Returns the period starts of a forecast from one position."""
        inside = self.dates[place : place + self.horizon + 1]
        if len(inside) > self.horizon:
            return inside
        gap = self.dates[-1] - self.dates[-2]
        return inside.append(pd.Index([inside[-1] + gap]))

    def view(self, origin, place: int) -> _demand_paths.Demand | None:
        """Returns demand as it looked on one date, if enough was known."""
        known = self.rows[self.rows["available_at"] < origin]
        known = known.dropna(subset="actual")
        counts = known.groupby(["unique_id", "origin"]).size()
        if (counts * 2 >= self.horizon).sum() < _demand_paths.FEWEST:
            return None
        now = self.rows[self.rows["origin"] == origin]
        table = now.pivot(
            index="unique_id", columns="horizon", values="prediction"
        )
        point = np.nan_to_num(table.reindex(self.ids).to_numpy(dtype=float))
        errors = _demand_paths.Errors.read(known, self.ids, point)
        return _demand_paths.Demand(
            self.ids, self.edges(place), errors.whole, point, errors
        )


class Replay:
    """Runs all rules side by side on the same past dates.

    Attributes:
        rules: Kind and setting of each rule. A plan shifts the wanted level.
            Month and simple keep a number of periods of average sales.
        ratio: Time that an order for each item must last, relative to the
            usual item. The simple rule keeps more for slow deliveries.
        length: Days, or time steps, per period.
        step: Periods between two orders.
        begin: Period in which the first order arrives.
    """

    def __init__(self, past: Past, policy: order_policy.Policy):
        """Matches the past forecasts to the rhythm of the orders.

        Args:
            past: Forecasts from one review apart and what was sold.
            policy: Lead times, limits and wanted levels.
        """
        self._past, self._policy = past, policy
        self._places = past.dates.get_indexer(past.origins)
        edges = past.edges(self._places[-1])
        self.length = order_policy.span(edges) / (len(edges) - 1)
        self.step = int(order_policy.periods(edges, policy.review))
        gaps = np.diff(self._places)
        if len(gaps) == 0 or (gaps != self.step).any():
            raise ValueError(
                "Past forecasts must start one review apart, here "
                f"{self.step} periods. Set step={self.step}"
            )
        usual = np.median(policy.lead.usual)
        self._lead = int(order_policy.periods(edges, usual))
        span = self._lead + self.step
        month = max(_MONTH / self.length, span)
        waits = policy.lead.usual / self.length + self.step
        self.ratio = waits / np.median(waits)
        self.begin = 0
        self.rules = [("plan", safety) for safety in _SAFETY]
        self.rules += [("month", month)]
        self.rules += [("simple", span * cover) for cover in _COVERS]

    @property
    def demand(self) -> np.ndarray:
        """Returns what customers bought per item and period."""
        return self._past.demand

    def run(self) -> tuple[list[order_shelf.Shelf], int]:
        """Plays every rule.

        Returns:
            The shelf of each rule, and the number of orders. The first order
            arrives in period begin.
        """
        first, views = self._views()
        shelves = self._shelves(first, views[first])
        rng = np.random.default_rng(0)
        for number, view in views.items():
            place = self._places[number]
            due = place + self._arrival(place, rng)
            for rule, shelf in zip(self.rules, shelves):
                shelf.order(self._order(rule, shelf, place, view), due)
            wait = self._lead if number == max(views) else 0
            for step in range(place, place + self.step + wait):
                for shelf in shelves:
                    shelf.play(step, self._past.demand[:, step])
        self.begin = self._places[first] + self._lead
        return shelves, len(views)

    def _arrival(self, place: int, rng) -> np.ndarray:
        """Draws the periods that the deliveries of one date take."""
        seen = self._policy.lead.draws(1000, 2)
        days = seen[:, rng.integers(seen.shape[1])]
        return order_policy.periods(self._past.edges(place), days)

    def _views(self) -> tuple[int, dict]:
        """Collects the dates on which enough past errors were known."""
        views = {}
        for number, place in enumerate(self._places):
            view = self._past.view(self._past.origins[number], place)
            if view is not None:
                views[number] = view
        if len(views) < 4:
            raise ValueError(
                f"Only {len(views)} past dates can be replayed. Pass a larger "
                "replay, or a longer history"
            )
        return min(views), views

    def _average(self, place: int) -> np.ndarray:
        """Returns average sales per period over the quarter before."""
        width = max(1, round(_QUARTER / self.length))
        return self._past.demand[:, max(0, place - width) : place].mean(axis=1)

    def _shelves(self, first: int, view) -> list[order_shelf.Shelf]:
        """Starts every rule with the same stock."""
        place = self._places[first]
        stock = self._average(place) * (self._lead + self.step)
        stock = np.ceil(stock) if view.whole else stock
        edges = self._past.edges(place)
        length = len(self._past.dates) + self._past.horizon + 1
        life = self._policy.schedule(edges, 1).life
        return [order_shelf.Shelf(stock, length, life) for _ in self.rules]

    def _order(self, rule, shelf, place: int, view) -> np.ndarray:
        """Returns the units that one rule orders on one date."""
        kind, setting = rule
        if kind != "plan":
            target = setting * self._average(place)
            target = target * (self.ratio if kind == "simple" else 1)
            return order_shelf.fill_up(
                target, shelf, place, self._policy.limits
            )
        policy = dataclasses.replace(self._policy, safety=setting)
        coming = shelf.coming[:, place : place + self._past.horizon]
        outlook = policy.outlook(view, shelf.total, coming, _PATHS)
        return policy.decide(outlook)[0]
