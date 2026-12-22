# SPDX-License-Identifier: SUL-1.0
"""Explains in a few sentences how far the groups can be trusted."""

import collections
from collections import abc

import pandas as pd

from falak_ml.groups import _compare
from falak_ml.groups import _sentences
from falak_ml.tables import _columns

BASELINE = "one group"
_MOST_NAMES = 4


def board(
    trials: list[_compare.Trial], chosen: _compare.Trial | None
) -> pd.DataFrame:
    """Lists every method and number of groups, the choice first."""
    rows = [
        {
            "model": BASELINE,
            "groups": 1,
            "chosen": chosen is None,
            "real": False,
        }
    ]
    for trial in trials:
        rows.append(
            {
                "model": trial.model,
                "groups": trial.groups,
                "chosen": trial is chosen,
                "real": trial.real,
                "stability": trial.stability,
                "shuffled": trial.shuffled,
                "separation": trial.separation,
                "surety": trial.surety,
                "silhouette": trial.silhouette,
                "seconds": trial.seconds,
            }
        )
    table = pd.DataFrame(rows)
    order = ["chosen", "real", "surety"]
    return table.sort_values(
        order, ascending=False, kind="stable", ignore_index=True
    )


def _verdict(
    trials: list[_compare.Trial], chosen: _compare.Trial | None, noun: str
) -> list[str]:
    """Says whether the groups are real and how that was tested."""
    tried = len({trial.model for trial in trials})
    methods = f"{tried} methods" if tried > 1 else "One method"
    if chosen is None:
        return [
            f"There are no clear groups here. {methods} divided the {noun}, "
            "but no division had fewer rows between its groups than inside "
            "them and came back when only half of the rows were used.",
            "Treat all of them as one group. To cut them up anyway, for "
            "example into 3 mailing lists, pass groups=3.",
        ]
    tested = (
        f"Two halves of the {noun}, divided separately, agreed "
        f"{chosen.stability:.2f}, where 1 is perfect and 0 is chance. "
        f"Between the two closest groups, {chosen.separation:.0%} of the "
        "usual rows are missing."
    )
    if chosen.real:
        return [tested]
    return [
        "Caution: these are not natural groups. You asked for this number, "
        f"but the {noun} don't fall apart that way. The borders are arbitrary.",
        tested,
    ]


def _left_out(columns: abc.Iterable[_columns.Column]) -> list[str]:
    """Names the columns that had no say."""
    reasons = collections.defaultdict(list)
    for item in columns:
        if item.role == "ignored":
            reasons[item.note].append(str(item.name))
    parts = []
    for reason, names in reasons.items():
        if len(names) > _MOST_NAMES:
            rest = len(names) - _MOST_NAMES + 1
            names = [*names[: _MOST_NAMES - 1], f"{rest} more"]
        parts.append(", ".join(names) + f" ({reason})")
    return ["Left out: " + "; ".join(parts) + "."] if parts else []


def write(
    trials: list[_compare.Trial],
    chosen: _compare.Trial | None,
    sentences: list[str],
    columns: abc.Iterable[_columns.Column],
    kind: str,
    counts: tuple[int, int],
) -> str:
    """Writes the report.

    Args:
        trials: Scores of all methods.
        chosen: The division in use, or None without groups.
        sentences: One description per group.
        columns: Columns with their roles.
        kind: table, series or transactions.
        counts: Number of items and of items that fit no group well.
    """
    noun = _sentences.NOUNS[kind]
    lines = []
    if chosen is not None:
        lines.append(
            f"{len(sentences)} groups in {counts[0]:,} {noun}, found by "
            f"{chosen.model}."
        )
    lines += _verdict(trials, chosen, noun)
    if chosen is not None:
        lines += sentences
    if counts[1]:
        verb = "is" if counts[1] == 1 else "are"
        lines.append(
            f"{counts[1]:,} of the {noun} {verb} far from all others. "
            "See outliers()."
        )
    return "\n".join(lines + _left_out(columns))
