# SPDX-License-Identifier: SUL-1.0
"""Writes numbers and ranges the same way in every report."""

import math


def number(value: float) -> str:
    """Keeps three digits that matter and marks thousands."""
    if not math.isfinite(value):
        return "unknown"
    if value == 0:
        return "0"
    digits = max(0, 2 - math.floor(math.log10(abs(value))))
    text = f"{value:,.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def percent(share: float) -> str:
    """Writes a share as a percentage."""
    return f"{number(100 * share)}%"


def span(low: float, high: float, level: float, write=number) -> str:
    """Writes the two ends of a range."""
    return f"{level:.0%} range {write(low)} to {write(high)}"


def listed(names, most: int = 5) -> str:
    """Joins the first names and counts the rest."""
    names = [str(name) for name in names]
    if len(names) > most:
        return ", ".join(names[:most]) + f" and {len(names) - most} more"
    first = ", ".join(names[:-1])
    return f"{first} and {names[-1]}" if first else names[-1]


def clear(low: float, high: float) -> bool:
    """Whether a range leaves zero out."""
    return low > 0 or high < 0
