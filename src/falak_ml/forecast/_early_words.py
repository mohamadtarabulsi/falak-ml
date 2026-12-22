# SPDX-License-Identifier: SUL-1.0
"""Say in words how well series can be forecast."""

import pandas as pd

from falak_ml.forecast import _plain_words as plain

YES, MAYBE, HARD = "yes", "maybe", "hard to beat"
NOISE, SHORT, CONSTANT = "noise", "too short", "constant"
_SHOWN = 3


def rounded(share: float) -> str:
    """Writes a share in steps of 5%, as the tests are not finer."""
    return f"{5 * round(20 * share)}"


def overall(verdict: str, low: float, high: float, rule: str) -> str:
    """Answers for all series together."""
    if verdict == YES:
        return (
            f"Yes, probably {rounded(low)} to {rounded(high)}% better than "
            f"repeating {rule}."
        )
    if verdict == MAYBE:
        return (
            f"Maybe a little: up to {rounded(high)}% better than repeating "
            f"{rule}, and possibly no better."
        )
    return f"Hard to beat: repeating {rule} does about as well as any method."


def each(row, freq) -> str:
    """Answers for one series."""
    if row.verdict == SHORT:
        return (
            f"Too little history: {row.more_rows:,} more "
            f"{plain.unit(row.more_rows, freq)} needed."
        )
    if row.verdict == CONSTANT:
        return "The value never changes, so repeat it."
    if row.verdict == NOISE:
        return "Looks like noise: use its average, no model will do better."
    if row.verdict == YES:
        return (
            f"Yes, about {rounded(row.gain)}% better than repeating "
            f"{row.reference}."
        )
    if row.verdict == MAYBE:
        return f"Maybe a little better than repeating {row.reference}."
    return f"Hard to beat repeating {row.reference}."


def groups(table: pd.DataFrame) -> list[str]:
    """Lists the series for which the general answer is wrong."""
    texts = {
        NOISE: (
            "looks like noise. Use its average, no model will do better",
            "look like noise. Use their average, no model will do better",
        ),
        CONSTANT: (
            "never changes. Repeat the value",
            "never change. Repeat the value",
        ),
        SHORT: (
            "has too little history to test",
            "have too little history to test",
        ),
    }
    lines = []
    for verdict, (one, many) in texts.items():
        names = table.loc[table["verdict"] == verdict, "unique_id"].tolist()
        if names:
            shown = plain.listed(names, _SHOWN)
            text = one if len(names) == 1 else many
            lines.append(
                f"{len(names):,} of {len(table):,} series {text}: {shown}."
            )
    return lines
