# SPDX-License-Identifier: SUL-1.0
"""Write a value, such as zero, for periods that have no row."""

import pandas as pd

from falak_ml.forecast import _blank_marks as marks
from falak_ml.forecast import _cleaning_late as reports
from falak_ml.forecast import _frequencies
from falak_ml.forecast._cleaning_work import KEYS, ROW, Work


def _marks(rows: pd.DataFrame) -> list[str]:
    """Names the columns that mark some periods, as with a promotion.

    One that never changes in a series marks the whole series.
    """
    others = rows.columns.difference([ROW, *KEYS, "y"], sort=False)
    names = [name for name in others if marks.means_no(rows[name])]
    counts = rows.groupby("unique_id")[names].nunique(dropna=False)
    return [name for name in names if counts[name].max() > 1]


def fill(work: Work, value: float, freq: str) -> None:
    """Adds a row for every period that a series has none for.

    The last periods of a series that is reported late stay without a row.
    Other columns take the value before, unless a blank there means no.
    """
    frame = work.frame
    offset = _frequencies.rule(freq)
    dates = pd.date_range(frame["ds"].min(), frame["ds"].max(), freq=offset)
    names = frame["unique_id"].unique()
    grid = pd.MultiIndex.from_product([names, dates], names=KEYS)
    dense = frame.set_index(KEYS).reindex(grid).reset_index()
    first = frame.groupby("unique_id")["ds"].min()
    dense = dense[dense["ds"] >= dense["unique_id"].map(first)]
    # Later rows only announce inputs, such as a planned promotion.
    known = frame[frame["y"].notna()]
    if known.empty:
        return
    late, end = reports.ends(known, freq), known["ds"].max()
    # Without any entry, map stops in pandas 3.
    last = late.reindex(dense["unique_id"]).fillna(end)
    last = last.set_axis(dense.index)
    dense = dense[dense[ROW].notna() | (dense["ds"] <= last)]
    absent = dense[ROW].isna()
    marked = _marks(frame[frame["ds"] <= end])
    kept = frame.columns.difference([ROW, *KEYS, "y", *marked], sort=False)
    dense.loc[absent, kept] = dense.groupby("unique_id")[kept].ffill()[absent]
    dense["y"] = dense["y"].mask(absent, value)
    if absent.any():
        work.notes.append(
            f"Added {int(absent.sum()):,} periods without a row as {value:g}"
        )
    work.notes += reports.note(late)
    work.frame = dense[frame.columns].reset_index(drop=True)
