# SPDX-License-Identifier: SUL-1.0
"""Splits a table of prices into clean series."""

import pandas as pd

from falak_ml.markets import _price_columns

FEWEST = 300
# Steps that are enough. More of them take long and say little about today.
_MOST = 10_000


def clean(
    prices: pd.DataFrame, days: bool = True
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Returns the series that are long enough, in order of time.

    Args:
        prices: Moment, name and close, with open, high and low if known.
        days: Whether to turn bars within days into days.

    Returns:
        The rows of each name, and sentences about what was left out.
    """
    good = prices["moment"].notna() & prices.drop(
        columns=["moment", "name"]
    ).gt(0).all(axis=1)
    notes = []
    if count := int((~good).sum()):
        notes.append(f"{count:,} rows without a date or a price were left out.")
    found, short = {}, 0
    for name, rows in prices[good].groupby("name", sort=False):
        rows = rows.sort_values("moment", kind="stable")
        rows = rows.drop_duplicates("moment", keep="last")
        if days:
            rows = _price_columns.daily(rows, FEWEST)
        if len(rows) < FEWEST or rows["close"].nunique() < FEWEST // 10:
            short += 1
            continue
        found[str(name)] = rows[-_MOST:].reset_index(drop=True)
    if short:
        notes.append(
            f"{short:,} of the prices have fewer than {FEWEST} steps, or "
            "hardly change, and were left out."
        )
    return found, notes
