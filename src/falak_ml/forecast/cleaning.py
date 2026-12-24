# SPDX-License-Identifier: SUL-1.0
"""Repair a messy history and list every change that was made."""

from collections import abc
import dataclasses

import pandas as pd

from falak_ml.forecast import _cleaning_steps as steps
from falak_ml.forecast import _cleaning_work
from falak_ml.forecast.data import DataSource

AUTO = ("duplicates", "codes", "typos", "units", "unfinished")
ALL = (*AUTO, "zeros", "stuck", "stockouts")
_SHOWN = 10


def _example(row) -> str:
    """Writes one change on a line."""
    new = row.action if pd.isna(row.new) else f"to {row.new:,.10g}"
    old = row.old if isinstance(row.old, str) else f"{row.old:,.10g}"
    date = _cleaning_work.day(row.ds)
    return f"{row.unique_id} {date}: {old} {new}"


@dataclasses.dataclass(frozen=True, eq=False)
class CleanData:
    """A repaired history with a record of each change.

    Print it to read a summary. The table that was passed in stays as it was.

    Attributes:
        data: Rows sorted by series and date, ready for Predictor. Values that
            could not be right are blank.
        changes: One row per value that is now blank, removed, rescaled or
            raised, with its position in the source, the old value and the
            reason.
        findings: Things that look odd and were left alone. The fix column
            names the option that would repair them, if there is one.
        notes: How text was read as numbers or dates.
        freq: Calendar of the rows.
        longest_gap: Most missing periods in a row before the common last
            date. Pass it to Predictor as max_gap.
    """

    data: pd.DataFrame
    changes: pd.DataFrame
    findings: pd.DataFrame
    notes: tuple[str, ...]
    freq: str | int
    longest_gap: int

    def __str__(self) -> str:
        lines = [
            f"{len(self.data):,} rows ready, {len(self.changes):,} changed or "
            f"removed, {len(self.findings):,} to look at"
        ]
        lines += [f"  {note}." for note in self.notes]
        for reason, rows in self.changes.groupby("reason", sort=False):
            lines.append(f"  Fixed {len(rows):,} x {reason}")
            lines += [f"    {_example(row)}" for row in rows[:3].itertuples()]
        for row in self.findings[:_SHOWN].itertuples():
            option = f' Add "{row.fix}" to fix to repair it.' if row.fix else ""
            lines.append(f"  Look at {row.unique_id}: {row.finding}.{option}")
        if len(self.findings) > _SHOWN:
            lines.append(f"  {len(self.findings) - _SHOWN:,} more in findings")
        if self.longest_gap:
            lines.append(
                f"  Longest run without a value: {self.longest_gap}. "
                f"Pass max_gap={self.longest_gap} to Predictor."
            )
        return "\n".join(lines)


def usual(rows: pd.DataFrame) -> tuple[str, ...]:
    """Lists the repairs of auto for a table with unique_id, ds and y."""
    if not steps.told_apart(rows):
        return tuple(name for name in AUTO if name != "duplicates")
    return AUTO


def _chosen(fix, auto: tuple[str, ...]) -> tuple[str, ...]:
    """Expands auto and all, and checks the names of the repairs."""
    presets = {"auto": auto, "all": ALL, "none": ()}
    if isinstance(fix, str):
        fix = presets.get(fix, (fix,))
    chosen = []
    for name in fix:
        chosen.extend(presets.get(name, (name,)))
    unknown = set(chosen).difference(ALL)
    if unknown:
        raise ValueError(f"fix accepts {ALL}, not {sorted(map(str, unknown))}")
    return tuple(chosen)


def clean_data(
    data: DataSource,
    *,
    freq: str | int | None = None,
    columns: abc.Mapping[str, str] | None = None,
    combine: str | None = None,
    empty: float | None = None,
    stock: str | None = None,
    fix: str | abc.Sequence[str] = "auto",
    as_of: str | pd.Timestamp | None = None,
) -> CleanData:
    """Repairs near-certain faults in a history and reports the doubtful ones.

    A value is judged by the rows before it and at most three after it, so
    scores on past dates stay honest. Three steps look at the whole history: the
    first rows of a series are judged together, a series with many suspected
    typos keeps them, and a change of unit is applied to all older rows.

    Args:
        data: Any read_data source with ds, y and optional unique_id. Numbers
            and dates may be text.
        freq: Calendar of the rows. By default it is worked out from the
            dates, which also works when some are missing.
        columns: Mapping from the names in the source to ds, y and unique_id.
        combine: How to turn several rows of one series and period into one.
            Use sum for sales or orders, mean for prices or temperatures, or
            last, first, min or max. Set freq to combine into longer periods.
        empty: Target for periods without any row, such as 0 for a list of
            orders. Rows of one period are then added up, unless combine says
            otherwise. The last periods of a series that is reported later
            than the others count as missing. By default all of them do.
            Other columns repeat the value before, but stay blank if they only
            mark some periods, such as those with a promotion.
        stock: Column with the units left at the end of each period, or a
            yes and no whether the item was in stock. A zero without stock
            becomes blank. A sale that emptied the shelf is raised to the
            demand to expect. By default likely gaps are only reported.
        fix: Repairs to apply. "auto" covers duplicates, codes, typos, units
            and unfinished. "all" adds zeros, stuck and stockouts. Pass a list
            of names for your own choice, such as ("auto", "zeros"), or "none"
            for a report without repairs. In a list of single sales, "auto"
            keeps equal rows, unless a column such as an order ID shows that
            one is a copy.
        as_of: Moment at which the data was taken, by default the current
            time. A period that ends later is unfinished.

    Returns:
        The repaired rows and a table of every change.

    Raises:
        ValueError: For missing columns, text that is neither a number nor a
            date, and several different rows for one date without combine.
    """
    work = _cleaning_work.read(data, columns)
    source = work.frame.drop(columns=_cleaning_work.ROW)
    chosen = _chosen(fix, usual(source))
    steps.mark_stock(work, stock)
    steps.drop_duplicates(work, "duplicates" in chosen)
    work.freq = steps.combine(work, freq, combine, empty)
    steps.empty_shelves(work)
    steps.judge(work, chosen)
    steps.finish(work, "unfinished" in chosen, as_of)
    steps.fallen(work)
    steps.sold_out(work)
    gap = steps.tidy(work)
    return CleanData(
        work.frame,
        work.table(),
        work.report(),
        tuple(work.notes),
        work.freq,
        gap,
    )
