# SPDX-License-Identifier: SUL-1.0
"""Writes numbers and lists the way people say them."""

from collections import abc

# Labels of a row that holds the sum of others.
TOTAL = "(?:grand )?totals?|all|sum|overall|gesamt"


def amount(value: float) -> str:
    """Rounds to three digits, or to whole units from a thousand on."""
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.3g}"


def plural(count: int, word: str) -> str:
    """Writes 1 item or 1,200 items."""
    ending = "" if count == 1 else "s"
    return f"{count:,} {word}{ending}"


def listed(names: abc.Iterable[object]) -> str:
    """Joins names with commas and a final and."""
    names = list(map(str, names))
    if len(names) < 2:
        return "".join(names)
    first = ", ".join(names[:-1])
    return f"{first} and {names[-1]}"
