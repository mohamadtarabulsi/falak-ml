# SPDX-License-Identifier: SUL-1.0
"""Write an order plan as a table and in plain sentences."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _order_policy as order_policy

_NAMED = 3


def _after(edges: pd.Index, wait: np.ndarray) -> pd.Index:
    """Adds days, or time steps, to today. Missing stands for never."""
    never = ~np.isfinite(wait)
    if isinstance(edges, pd.DatetimeIndex):
        days = pd.to_timedelta(np.where(never, 0, wait), unit="D")
        return (edges[0] + days).where(~never)
    return pd.Index(edges[0] + np.where(never, np.nan, wait))


def _reorder(policy, demand, outlook, quantity) -> np.ndarray:
    """Returns the days until the first chance to order that is needed.

    An item is safe to skip while it lasts, with the wanted certainty, until
    the delivery after that chance.
    """
    span = order_policy.span(demand.edges)
    length = span / (len(demand.edges) - 1)
    count = outlook.empty.shape[1]
    place = np.floor((1 - policy.level) * count).astype(int)
    ordered = np.sort(outlook.empty, axis=1)
    safe = ordered[np.arange(len(ordered)), np.minimum(place, count - 1)]
    safe = safe * length - policy.lead.usual - policy.review
    chances = np.maximum(np.floor(safe / policy.review), 0) + 1
    return np.where(quantity > 0, 0.0, chances * policy.review)


def table(demand, stock, incoming, policy, outlook) -> pd.DataFrame:
    """Lists the decision and the risk for every item.

    Args:
        demand: Possible demand.
        stock: Units on hand.
        incoming: Units on their way per period.
        policy: Lead times, limits and wanted level.
        outlook: What happens without an order.

    Returns:
        One row per item, the most urgent first.
    """
    quantity, reason = policy.decide(outlook)
    length = order_policy.span(demand.edges) / (len(demand.edges) - 1)
    lasting = np.median(outlook.empty, axis=1) * length
    frame = pd.DataFrame(
        {
            "unique_id": demand.ids,
            "order_now": quantity > 0,
            "quantity": quantity,
            "reorder_date": _after(
                demand.edges, _reorder(policy, demand, outlook, quantity)
            ),
            "arrives": _after(demand.edges, policy.lead.usual),
            "days_left": np.round(lasting, 1),
            "chance_out_before": outlook.early,
            "chance_out_after": (outlook.need > quantity[:, None]).mean(axis=1),
            "on_hand": stock,
            "on_order": incoming.sum(axis=1),
            "expected_demand": outlook.wanted,
            "limited_by": reason,
        }
    )
    if np.isfinite(policy.limits.budget):
        frame["cost"] = quantity * policy.limits.price
    if demand.whole:
        frame["quantity"] = frame["quantity"].round().astype("int64")
    order = ["order_now", "chance_out_before", "days_left"]
    return frame.sort_values(
        order, ascending=[False, False, True], kind="stable", ignore_index=True
    )


def _left_out(names: tuple[str, ...]) -> str:
    """Names items that can't be planned."""
    listed = ", ".join(names[:_NAMED])
    if len(names) == 1:
        return f"1 item in the stock table has no forecast: {listed}."
    return f"{len(names)} items in the stock table have no forecast: {listed}."


def _wanted(level: np.ndarray, tested) -> list[str]:
    """Explains the service level, and what it means for the cost."""
    usual = f"{level.min():.0%}"
    if np.ptp(level) > 0:
        usual += f" to {level.max():.0%}"
    found = [f"Each order should last in {usual} of all cases."]
    if tested is not None:
        ratio = level.mean() / (1 - level.mean())
        found.append(
            f"That makes a missing unit as bad as about {ratio:.2g} left-over "
            "ones, and the cost above counts it that way."
        )
    return found


def notes(policy, source, items, tested) -> tuple[str, ...]:
    """Collects what was assumed."""
    found = list(source.notes)
    if items.unknown:
        found.append(_left_out(items.unknown))
    if tested is not None and tested.safety:
        word = "more" if tested.safety > 0 else "less"
        found.append(
            f"On the {tested.orders[0]} earlier order dates it paid to keep "
            f"{word} stock than the settings ask for, so the plan does that."
        )
    if not policy.limits.by_cost:
        found += _wanted(policy.limits.level, tested)
    return tuple(found)


def _items(count: int) -> str:
    return f"{count:,} item" + "s" * (count != 1)


def _orders(frame: pd.DataFrame) -> str:
    """Counts the orders."""
    chosen, items = frame[frame["order_now"]], _items(len(frame))
    if chosen.empty:
        return f"Nothing to order today for {items}."
    count, units = len(chosen), chosen["quantity"].sum()
    text = f"Order {count:,} of {items} today, {units:,.10g} units in total"
    if "cost" in frame:
        spent = frame["cost"].sum()
        text += f" for {spent:,.2f}"
    return text + "."


def _urgent(frame: pd.DataFrame) -> list[str]:
    """Names the items that an order today cannot save."""
    late = frame[frame["chance_out_before"] >= 0.5]
    if late.empty:
        return []
    late = late.sort_values("chance_out_before", ascending=False)
    names = ", ".join(
        f"{row.unique_id} ({row.chance_out_before:.0%})"
        for row in late[:_NAMED].itertuples()
    )
    more = f" and {len(late) - _NAMED:,} more" if len(late) > _NAMED else ""
    return [
        "Likely to run out before an order placed today arrives: "
        f"{names}{more}."
    ]


def _limited(frame: pd.DataFrame) -> list[str]:
    """Counts the orders that a limit cut."""
    counts = frame.loc[frame["limited_by"] != "", "limited_by"].value_counts()
    return [
        f"The {name} cut the order of {_items(count)}."
        for name, count in counts.items()
    ]


def _tested(replay: pd.DataFrame) -> list[str]:
    """Compares the plan with the best simple rule on later past dates."""
    plan = replay.iloc[0]
    simple = replay[replay["rule"].str.startswith("keep")]
    best = simple.loc[simple["cost"].idxmin()]
    change = plan.cost / best.cost - 1 if best.cost else 0.0
    word = "less" if change < 0 else "more"
    lines = [
        f"On later past dates the plan cost {plan.cost:,.4g} per order date, "
        f"against {best.cost:,.4g} for the best simple rule ({best.rule}): "
        f"{abs(change):.1%} {word}. It served {plan.fill_rate:.1%} of demand "
        f"(simple rule {best.fill_rate:.1%}) with {plan.average_stock:,.4g} "
        "units in stock on average (simple rule "
        f"{best.average_stock:,.4g})."
    ]
    if change >= 0:
        lines.append(
            "The simple rule did at least as well here. Use it, or improve "
            "the forecast first."
        )
    return lines


def explain(frame, replay, extra) -> str:
    """Joins the sentences of a report."""
    lines = [_orders(frame), *_urgent(frame), *_limited(frame)]
    if replay is not None:
        lines += _tested(replay)
    return "\n".join([*lines, *extra])
