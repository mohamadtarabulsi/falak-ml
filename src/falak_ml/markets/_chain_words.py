# SPDX-License-Identifier: SUL-1.0
"""Explains the numbers of an option chain in plain sentences."""

import numpy as np
import pandas as pd

_SHOWN = 4
# Share of all open gamma below which the dealers' part is no direction.
_EVEN = 0.05


def _money(value: float) -> str:
    return f"{value:,.2f}" if abs(value) < 1000 else f"{value:,.0f}"


def _large(value: float) -> str:
    for size, word in ((1e9, "billion"), (1e6, "million"), (1e3, "thousand")):
        if abs(value) >= size:
            return f"{abs(value) / size:,.1f} {word}"
    return f"{abs(value):,.0f}"


def _expiry(row: pd.Series) -> str:
    """Describes the move that one expiry expects."""
    days = max(1, round(row["days"]))
    unit = "day" if days == 1 else "days"
    low, high = _money(row["low"]), _money(row["high"])
    move, vol = row["expected_move"], row["volatility"]
    return (
        f"- In {days:,} {unit}: about ±{move:.1%}, so between {low} and {high} "
        f"two times out of three. Volatility {vol:.0%} per year."
    )


def _tilt(rows: pd.DataFrame) -> list[str]:
    """Compares insurance against a fall with bets on a rise."""
    skew = rows["skew"].dropna()
    if skew.empty:
        return []
    first = skew.iloc[0]
    if abs(first) < 0.01:
        return ["- Falls and rises are insured at about the same price."]
    more, less = ("fall", "rise") if first > 0 else ("rise", "fall")
    return [
        f"- Protection against a {more} costs more than against a {less}: "
        f"{abs(first) * 100:.1f} points of volatility at the first expiry."
    ]


def _shape(rows: pd.DataFrame) -> list[str]:
    vols = rows["volatility"].dropna()
    if len(vols) < 2 or vols.iloc[0] < vols.iloc[-1] * 1.1:
        return []
    return [
        "- The near expiry is rougher than the far one, "
        f"{vols.iloc[0]:.0%} against {vols.iloc[-1]:.0%}. Something is "
        "expected soon, or the market is tense."
    ]


def _dealers(spot: pd.Series) -> list[str]:
    """Explains the gamma of the dealers with its assumption."""
    total = spot["dealer_gamma"]
    if not np.isfinite(total):
        return []
    if abs(total) < _EVEN * spot["gamma_open"]:
        return ["- Dealers hold about as much on both sides of a move."]
    way = "against" if total > 0 else "with"
    effect = "calms" if total > 0 else "amplifies"
    line = (
        f"- Dealers would trade about {_large(total)} {way} each move of 1%, "
        f"which {effect} it."
    )
    if np.isfinite(spot["turns_at"]):
        turn = _money(spot["turns_at"])
        line += f" That turns around {turn}."
    return [line + " This rests on who holds what, which is a guess."]


def about(name: str, spot: pd.Series, rows: pd.DataFrame) -> list[str]:
    """Describes one underlying.

    Args:
        name: Its name or an empty text.
        spot: Its price and the gamma of the dealers.
        rows: Its expiries.
    """
    known = rows[rows["expected_move"].notna()]
    price = _money(spot["price"])
    title = f"{name} at {price}" if name else f"The price is {price}"
    if known.empty:
        return [f"{title}: no expiry has enough usable quotes.", ""]
    lines = [f"{title}. The options expect these moves:"]
    lines += [_expiry(row) for _, row in known.head(_SHOWN).iterrows()]
    if len(known) > _SHOWN:
        later = len(known) - _SHOWN
        lines.append(f"- Later expiries are in the table: {later}.")
    lines += ["", "What else they say:"]
    said = [*_tilt(known), *_shape(known), *_dealers(spot)]
    ratio = spot["puts_per_call"]
    if np.isfinite(ratio):
        said.append(f"- {ratio:.2f} puts are open for each call.")
    return [*lines, *(said or ["- Nothing unusual."]), ""]


def quality(contracts: pd.DataFrame) -> list[str]:
    """Counts what is wrong with the quotes."""
    good = contracts["problem"].eq("")
    lines = [f"- {good.sum():,} of {len(contracts):,} contracts are usable."]
    for problem, count in (
        contracts.loc[~good, "problem"].value_counts().items()
    ):
        lines.append(f"- {count:,}: {problem}.")
    return lines
