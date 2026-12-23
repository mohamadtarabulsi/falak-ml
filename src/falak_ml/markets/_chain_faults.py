# SPDX-License-Identifier: SUL-1.0
"""Finds quotes that contradict each other, so that one must be wrong."""

import numpy as np
import pandas as pd


def _pairs(one: pd.DataFrame, side: int, shrink: float) -> pd.Series:
    """Marks contracts beside a cheaper one that is worth at least as much.

    Args:
        one: Contracts of one kind and expiry, by strike.
        side: 1 for calls and -1 for puts.
        shrink: Present value of one unit at expiry.
    """
    strike = one["strike"].to_numpy()
    bid, ask = one["low"].to_numpy(), one["high"].to_numpy()
    # A call with a lower strike pays more, as does a put with a higher one.
    dearer, cheaper = (0, 1) if side > 0 else (1, 0)
    ends = [slice(None, -1), slice(1, None)]
    better, worse = ends[dearer], ends[cheaper]
    width = np.diff(strike) * shrink
    order = bid[worse] > ask[better]
    apart = bid[better] - ask[worse] > width
    wrong = np.zeros(len(one), dtype=bool)
    wrong[:-1] |= order | apart
    wrong[1:] |= order | apart
    return pd.Series(wrong, index=one.index)


def _triples(one: pd.DataFrame) -> pd.Series:
    """Marks contracts that sell for more than their neighbors would cost."""
    strike = one["strike"].to_numpy()
    bid, ask = one["low"].to_numpy(), one["high"].to_numpy()
    wrong = np.zeros(len(one), dtype=bool)
    if len(one) > 2:
        share = (strike[2:] - strike[1:-1]) / (strike[2:] - strike[:-2])
        wrong[1:-1] = bid[1:-1] > share * ask[:-2] + (1 - share) * ask[2:]
    return pd.Series(wrong, index=one.index)


def find(chain: pd.DataFrame, rate: float) -> pd.Series:
    """Tells which quotes would let somebody earn money without any risk.

    Two or three contracts are bought at the ask and sold at the bid, so that
    the spread can't be the reason.

    Args:
        chain: Usable contracts with underlying, years, side, strike, bid and
            ask as low and high.
        rate: Interest per year.
    """
    wrong = pd.Series(False, index=chain.index)
    for (_, years, side), one in chain.groupby(["underlying", "years", "side"]):
        one = one.sort_values("strike").drop_duplicates("strike")
        if len(one) > 1:
            shrink = float(np.exp(-rate * years))
            found = _pairs(one, side, shrink) | _triples(one)
            wrong.loc[found.index] = found
    return wrong
