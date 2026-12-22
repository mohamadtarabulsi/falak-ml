# SPDX-License-Identifier: SUL-1.0
"""Apply one ordering policy to all items, today or on a past date."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _demand_paths
from falak_ml.forecast import _order_inputs
from falak_ml.forecast import _order_math as order_math

# Items per block, which bounds the memory for their demand paths.
_BLOCK = 500


def periods(edges: pd.Index, wait: np.ndarray) -> np.ndarray:
    """Converts days from now into whole forecast periods, rounded up.

    Args:
        edges: Start of each period and the end of the last one.
        wait: Days, or time steps on an integer calendar.

    Returns:
        First period that starts at least that many days from now. The number
        of edges stands for anything after the last one.
    """
    values, back = np.unique(np.asarray(wait, float), return_inverse=True)
    if isinstance(edges, pd.DatetimeIndex):
        values = pd.to_timedelta(values, unit="D")
    found = np.asarray(edges.searchsorted(edges[0] + values, side="left"))
    return found[back].reshape(np.shape(wait))


def span(edges: pd.Index) -> float:
    """Returns the days, or time steps, between the first and last edge."""
    length = edges[-1] - edges[0]
    if isinstance(edges, pd.DatetimeIndex):
        return length / pd.Timedelta(days=1)
    return float(length)


@dataclasses.dataclass(frozen=True, eq=False)
class Policy:
    """When orders arrive, what limits them and how safe they should be.

    Attributes:
        lead: Lead times per item.
        review: Days between two chances to order.
        life: Days that a delivered unit can be sold.
        limits: Costs, packs and limits.
        safety: Shift of the wanted level on the log odds scale.
    """

    lead: _order_inputs.LeadTimes
    review: float
    life: np.ndarray
    limits: order_math.Limits
    safety: float = 0.0

    @property
    def level(self) -> np.ndarray:
        """Returns the share of paths that each order should cover."""
        odds = self.limits.shortage / self.limits.surplus
        return 1 - 1 / (1 + odds * np.exp(self.safety))

    def check(self, edges: pd.Index) -> None:
        """Rejects a forecast that ends before the next delivery."""
        days = float(self.lead.late.max()) + self.review
        if periods(edges, days) < len(edges):
            return
        length = span(edges) / (len(edges) - 1)
        raise ValueError(
            f"An order has to last for {days:g} days (lead time plus the time "
            f"until the next order), but the forecast covers "
            f"{len(edges) - 1} periods. Forecast at least "
            f"{int(np.ceil(days / length - 1e-9))} periods"
        )

    def schedule(self, edges: pd.Index, size: int) -> order_math.Schedule:
        """Places this delivery and the next one on the forecast periods."""
        horizon = len(edges) - 1
        first = periods(edges, self.lead.draws(size, 0))
        second = periods(edges, self.review + self.lead.draws(size, 1))
        arrive = np.minimum(first, horizon - 1)
        until = np.clip(second, arrive, horizon)
        life = np.floor(self.life * horizon / span(edges) + 1e-9)
        return order_math.Schedule(arrive, until, np.maximum(life, 1))

    def outlook(
        self,
        demand: _demand_paths.Demand,
        stock: np.ndarray,
        incoming: np.ndarray,
        count: int,
    ) -> order_math.Outlook:
        """Plays all demand paths without a new order, block by block."""
        size = demand.size(count)
        plan = self.schedule(demand.edges, size)
        parts = []
        for start in range(0, len(demand.ids), _BLOCK):
            rows = np.arange(start, min(start + _BLOCK, len(demand.ids)))
            part = order_math.Schedule(
                plan.arrive[rows], plan.until[rows], plan.life[rows]
            )
            parts.append(
                order_math.look_ahead(
                    demand.paths(rows, count), stock[rows], incoming[rows], part
                )
            )
        names = [field.name for field in dataclasses.fields(parts[0])]
        return order_math.Outlook(
            *(
                np.concatenate([getattr(p, name) for p in parts])
                for name in names
            )
        )

    def decide(self, outlook: order_math.Outlook):
        """Chooses the units per item and names what limited them."""
        return order_math.decide(outlook, self.limits, self.level)
