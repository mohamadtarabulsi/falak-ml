# SPDX-License-Identifier: SUL-1.0
"""Measures whether manual changes made a forecast better."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _log_tables as tables
from falak_ml.forecast import _validation
from falak_ml.forecast import no_change

_SIZES = {"up to 10%": 0.1, "10% to 25%": 0.25, "over 25%": np.inf}
_STATUS = {
    "better": "helped",
    "worse": "hurt",
    "unclear": "unclear",
    "identical": "unclear",
    "too_few": "too few dates",
}


@dataclasses.dataclass(frozen=True, eq=False)
class AdjustmentReport:
    """How manual changes compare with the untouched forecast.

    Attributes:
        verdict: The result in words.
        table: One row for all changes and one per person, reason, size and
            direction. gain is the share of the mean absolute error that the
            changes removed, and is negative if they added to it. result says
            helped or hurt once it is clear.
        changes: Every change that counts, with its outcome and both errors.
        notes: Which groups helped or hurt, and which changes don't count.
    """

    verdict: str
    table: pd.DataFrame
    changes: pd.DataFrame
    notes: tuple[str, ...]

    def __str__(self):
        lines = [self.verdict, *self.notes]
        if len(self.table):
            shown = self.table.to_string(
                index=False, float_format="{:.3g}".format
            )
            lines += ["", shown]
        return "\n".join(lines)


def _summary(rows, by, name, confidence) -> dict:
    """Averages the errors by forecast date and tests the difference."""
    rows = rows.assign(gap=rows["loss"] - rows["reference_loss"])
    result = no_change.summarize(rows, confidence)
    return {
        "by": by,
        "group": name,
        "changes": len(rows),
        "dates": result["origins"],
        "error_before": result["no_change"],
        "error_after": result["loss"],
        **{key: result[key] for key in ("gap", "p_value", "status", "skill")},
    }


def _whole(rows: pd.DataFrame) -> pd.DataFrame:
    """Compares the last value of each forecast with the untouched one."""
    last = rows.drop_duplicates([*tables.KEYS, "origin"], keep="last")
    return last.assign(reference_loss=(last["original"] - last["y"]).abs())


def _groups(rows: pd.DataFrame) -> dict[str, pd.Series]:
    """Names the person, reason, size and direction of every change."""
    with np.errstate(divide="ignore"):
        size = (rows["new"] / rows["old"] - 1).abs().fillna(np.inf)
    return {
        "person": rows["who"],
        "reason": rows["reason"],
        "size": pd.cut(
            size.round(9),
            [-np.inf, *_SIZES.values()],
            labels=list(_SIZES),
        ).astype(object),
        "direction": pd.Series(
            np.where(rows["new"] > rows["old"], "up", "down"), rows.index
        ),
    }


def _table(rows: pd.DataFrame, confidence: float) -> pd.DataFrame:
    """Judges all changes at once, then each group of changes.

    A change of a change is measured against the value it replaced, so that
    nobody is blamed for the step before. The rows for all changes compare
    the final value with the untouched forecast.
    """
    parts = [
        pd.DataFrame([_summary(_whole(rows), "all", "all", confidence)]),
        pd.DataFrame(
            _summary(rows[names == name], by, name, confidence)
            for by, names in _groups(rows).items()
            for name in sorted(names.unique())
        ),
    ]
    for part in parts:
        no_change.decide(part, confidence)
    table = pd.concat(parts, ignore_index=True)
    table = table.assign(result=table["status"].map(_STATUS))
    return table.rename(columns={"skill": "gain", "p_holm": "p"})[
        [
            *("by", "group", "changes", "dates", "error_before"),
            *("error_after", "gain", "p", "result"),
        ]
    ]


def _verdict(whole) -> str:
    """Says whether the changes were worth making."""
    if np.isfinite(whole.gain) and whole.gain:
        side = "lower" if whole.gain > 0 else "higher"
        size = f"{abs(whole.gain):.1%} {side} than"
    else:
        size = "about the same as"
    found = (
        f"The error of {whole.changes} changed forecasts is {size} without "
        f"the changes, over {whole.dates} forecast dates."
    )
    if whole.result == "too few dates":
        return f"Too few forecast dates to judge. {found}"
    start = {
        "helped": "Adjustments helped.",
        "hurt": "Adjustments hurt.",
    }.get(whole.result, "It isn't clear whether adjustments help.")
    return f"{start} {found}"


def _notes(table, late: int, waiting: int, replay: bool) -> list[str]:
    """Names the groups with a clear result and the changes left out."""
    notes = ["This checks past changes, not live ones."] if replay else []
    for result in ("helped", "hurt"):
        rows = table[(table["result"] == result) & (table["by"] != "all")]
        if len(rows):
            names = ", ".join(
                f"{row.by} {row.group}" for row in rows.itertuples()
            )
            notes.append(f"Clearly {result}: {names}.")
    if late:
        notes.append(f"Left out: {late} made after the period had ended.")
    if waiting:
        notes.append(f"Without an outcome so far: {waiting}.")
    return notes


def build(
    changes: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    replay: bool,
    confidence: float,
) -> AdjustmentReport:
    """Joins changes with outcomes and compares the errors.

    Args:
        changes: Rows of the log.
        outcomes: Rows with unique_id, ds and y.
        replay: Whether changes to past dates count.
        confidence: Level for a clear result.
    """
    confidence = _validation.share(confidence, "confidence", 0.5)
    late = changes["late"].eq(True) & (not replay)
    rows = changes[~late].merge(
        outcomes[[*tables.KEYS, "y"]], on=tables.KEYS, how="left"
    )
    known = rows["y"].notna()
    waiting, rows = int((~known).sum()), rows[known]
    rows = rows.assign(
        reference_loss=(rows["old"] - rows["y"]).abs(),
        loss=(rows["new"] - rows["y"]).abs(),
    )
    if rows.empty:
        verdict, table = "No change has an outcome yet.", pd.DataFrame(
            columns=["by", "result"]
        )
    else:
        table = _table(rows, confidence)
        verdict = _verdict(next(table.itertuples()))
    shown = rows.rename(
        columns={"reference_loss": "error_before", "loss": "error_after"}
    )
    return AdjustmentReport(
        verdict,
        table,
        shown.reset_index(drop=True),
        tuple(_notes(table, int(late.sum()), waiting, replay)),
    )
