# SPDX-License-Identifier: SUL-1.0
"""Finds text that can be read as a number in one way only."""

import pandas as pd

# Points that may separate thousands, as in 1.250.
THOUSANDS = r"[+-]?[1-9]\d{0,2}(?:\.\d{3})+"
# Share of numbers that may be slips of the pen.
_SLIPS = 0.02


def _only(decimal: str, group: str) -> str:
    """Builds a pattern for numbers that can only have this decimal sign.

    With a comma, these are 37,6 and 0,125 and 1250,125 and 1.250,125 and
    1.250.000, but not 1,250.
    """
    return (
        r"[+-]?(?:"
        rf"\d*{decimal}(?:\d{{1,2}}|\d{{4,}})(?:e[+-]?\d+)?"
        rf"|(?:0\d*|\d{{4,}}){decimal}\d+"
        rf"|\d{{1,3}}(?:{group}\d{{3}})+{decimal}\d+"
        rf"|\d{{1,3}}(?:{group}\d{{3}}){{2,}})"
    )


def decimal_comma(text: pd.Series) -> bool | None:
    """Tells whether numbers have a decimal comma, if that is certain.

    Args:
        text: Numbers without currencies and spaces.

    Returns:
        Nothing if all numbers can be read in two ways, such as 1,250.
    """
    comma = text.str.fullmatch(_only(",", r"\.")).sum()
    point = text.str.fullmatch(_only(r"\.", ",")).sum()
    marked = text.str.contains("[.,]").sum()
    if comma == point or max(comma, point) <= _SLIPS * marked:
        return None
    return bool(comma > point)
