# SPDX-License-Identifier: SUL-1.0
"""Compare ordering rules on past dates and choose how safe to be."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _order_replay as order_replay
from falak_ml.forecast import _order_shelf as order_shelf

# A tuned setting replaces the given one only if it is better by this many
# standard errors over the order dates. Few dates prove little.
_CLEAR = 2.0


@dataclasses.dataclass(frozen=True, eq=False)
class Tested:
    """Result of a replay.

    Attributes:
        safety: Chosen shift of the wanted level.
        table: One row per rule with its results on the later dates.
        orders: Number of order dates that chose the setting, and that
            tested it.
    """

    safety: float
    table: pd.DataFrame
    orders: tuple[int, int]


def _per_order(shelf: order_shelf.Shelf, replay, count: int) -> dict:
    """Splits what happened into one block per order."""
    begin, step, demand = replay.begin, replay.step, replay.demand
    shape = (len(demand), count, step)

    def blocks(values):
        return values[:, begin : begin + count * step].reshape(shape)

    missing, left = blocks(shelf.missing), blocks(shelf.left)
    expired = blocks(shelf.expired).sum(axis=2)
    return {
        "missing": missing.sum(axis=2),
        "over": left[:, :, -1] + expired,
        "expired": expired,
        "demand": blocks(demand).sum(axis=2),
        "short": (missing > 1e-9).mean(axis=2),
        "late": (missing > 1e-9).any(axis=2),
        "stock": left.mean(axis=2),
    }


def _summary(result: dict, part: slice, limits) -> dict:
    """Adds up some of the orders of one rule."""
    data = {name: values[:, part] for name, values in result.items()}
    cost = limits.shortage @ data["missing"] + limits.surplus @ data["over"]
    wanted = data["demand"].sum()
    return {
        "costs": cost,
        "kept": 1 - data["late"].mean(axis=0),
        "cost": cost.mean(),
        "fill_rate": 1 - data["missing"].sum() / wanted if wanted else 1.0,
        "days_out": data["short"].mean(),
        "covered": 1 - data["late"].mean(),
        "average_stock": data["stock"].sum(axis=0).mean(),
        "expired": data["expired"].sum(axis=0).mean(),
    }


def _clear(gain: np.ndarray) -> bool:
    """Tells whether a gain per order date is more than chance."""
    error = gain.std(ddof=1) / np.sqrt(len(gain)) if len(gain) > 1 else np.inf
    return bool(gain.mean() > _CLEAR * error)


def _safest(plans: dict, target: float, by_cost: bool) -> float:
    """Picks the setting that did clearly best on the earlier dates."""
    given = plans[0.0]
    if by_cost:
        best = min(plans, key=lambda name: plans[name]["cost"])
        return best if _clear(given["costs"] - plans[best]["costs"]) else 0.0
    gap = target - given["kept"]
    if not _clear(gap) and not _clear(-gap):
        return 0.0
    kept = [name for name in plans if plans[name]["covered"] >= target]
    return min(kept) if kept else max(plans)


def _keep(cover: float, replay) -> str:
    """Names a simple rule."""
    text = f"keep {cover * replay.length:.4g} days of sales"
    if ("month", cover) in replay.rules or np.ptp(replay.ratio) < 1e-9:
        return text
    return f"{text}, more for slow deliveries"


def test(replay: order_replay.Replay, policy) -> Tested:
    """Tunes on the earlier order dates and compares on the later ones.

    Args:
        replay: Rules to play.
        policy: Ordering policy as given.

    Returns:
        The chosen setting and the scores of all rules on the later dates.
    """
    shelves, count = replay.run()
    limits, half = policy.limits, count // 2
    results = [_per_order(shelf, replay, count) for shelf in shelves]
    early = [_summary(result, slice(0, half), limits) for result in results]
    later = [_summary(result, slice(half, None), limits) for result in results]
    plans, simple = {}, {}
    for number, (kind, setting) in enumerate(replay.rules):
        (plans if kind == "plan" else simple)[setting] = number
    target = float(policy.level.mean())
    safety = _safest(
        {setting: early[number] for setting, number in plans.items()},
        target,
        limits.by_cost,
    )
    month, *covers = simple
    best = min(covers, key=lambda cover: early[simple[cover]]["cost"])
    rows = {"plan": later[plans[safety]]}
    if safety:
        rows["plan without tuning"] = later[plans[0.0]]
    rows[_keep(month, replay)] = later[simple[month]]
    rows[_keep(best, replay)] = later[simple[best]]
    table = pd.DataFrame(rows).T.drop(columns=["costs", "kept"])
    table = table.astype(float).rename_axis("rule").reset_index()
    return Tested(safety, table, (half, count - half))
