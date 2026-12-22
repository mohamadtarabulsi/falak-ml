# SPDX-License-Identifier: SUL-1.0
"""Sums up what each customer bought, how often and when."""

import pandas as pd

_DAY = pd.Timedelta(days=1)

RECENCY = "days since last purchase"
FIRST = "days since first purchase"
COUNT = "purchases"
EACH = "spent per purchase"
TOTAL = "total spent"
BETWEEN = "days between purchases"
UNEVEN = "unevenness of purchases"
APART = {TOTAL: "follows from purchases and spent per purchase"}


def describe(rows: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Turns transactions into one row of habits per customer.

    Amounts on the same day count as one purchase.

    Args:
        rows: Columns item, time and value.
        end: Day from which to count back.
    """
    days = rows.assign(time=rows["time"].dt.normalize())
    visits = days.groupby(["item", "time"], as_index=False)["value"].sum()
    gaps = visits.groupby("item")["time"].diff() / _DAY
    groups = visits.groupby("item")
    last, first = groups["time"].max(), groups["time"].min()
    between = gaps.groupby(visits["item"])
    total, count = groups["value"].sum(), groups.size()
    return pd.DataFrame(
        {
            RECENCY: (end.normalize() - last) / _DAY,
            FIRST: (end.normalize() - first) / _DAY,
            COUNT: count,
            EACH: total / count,
            BETWEEN: between.mean(),
            # Two purchases have one gap, which says nothing about rhythm.
            UNEVEN: between.std() / between.mean(),
            TOTAL: total,
        }
    )
