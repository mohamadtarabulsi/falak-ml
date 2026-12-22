# SPDX-License-Identifier: SUL-1.0
"""Load a messy table and keep a record of what happens to it."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _messy_text as text
from falak_ml.forecast.data import read_data
from falak_ml.forecast.panel import _series_ids, _timestamps

KEYS = ["unique_id", "ds"]
ROW = "_source_row"
STOCK = "_in_stock"
_CHANGES = ["row", *KEYS, "action", "old", "new", "reason"]
_FINDINGS = ["unique_id", "start", "end", "rows", "finding", "fix"]


@dataclasses.dataclass(eq=False)
class Work:
    """A history on its way through the repairs.

    Attributes:
        frame: Rows sorted by series and date, with their source position.
        changes: Tables of changed values.
        findings: Rows of the report on values left alone.
        notes: Sentences on how text was read.
        freq: Calendar, once known.
        named: Whether the source has a unique_id column.
    """

    frame: pd.DataFrame
    named: bool
    changes: list[pd.DataFrame] = dataclasses.field(default_factory=list)
    findings: list[tuple] = dataclasses.field(default_factory=list)
    notes: list[str] = dataclasses.field(default_factory=list)
    freq: str | int | None = None

    @property
    def codes(self) -> np.ndarray:
        """Returns the series position of each row."""
        return pd.factorize(self.frame["unique_id"])[0]

    def record(
        self, rows: pd.DataFrame, reason: str, action: str = "blank", new=np.nan
    ) -> None:
        """Lists the old and new targets of some rows."""
        if len(rows):
            table = rows[[ROW, *KEYS]].rename(columns={ROW: "row"})
            self.changes.append(
                table.assign(
                    action=action, old=rows["y"], new=new, reason=reason
                )
            )

    def doubt(
        self, mask, finding: str, fix: str = "", column: str = "y"
    ) -> None:
        """Reports the affected rows of each series in one line."""
        for key, rows in self.frame[mask].groupby("unique_id", sort=False):
            start, end = rows["ds"].iloc[[0, -1]]
            words = finding.format(
                count=len(rows),
                s="" if len(rows) == 1 else "s",
                start=day(start),
                value=rows[column].iloc[0],
                column=column,
            )
            self.findings.append((key, start, end, len(rows), words, fix))

    def table(self) -> pd.DataFrame:
        """Joins all changes in source order."""
        if not self.changes:
            return pd.DataFrame(columns=_CHANGES)
        table = pd.concat(self.changes, ignore_index=True)[_CHANGES]
        return table.sort_values("row", kind="stable", ignore_index=True)

    def report(self) -> pd.DataFrame:
        """Returns the findings that were left alone."""
        return pd.DataFrame(self.findings, columns=_FINDINGS)


def day(date) -> str:
    """Shortens midnight timestamps."""
    if isinstance(date, pd.Timestamp) and date == date.normalize():
        return date.strftime("%Y-%m-%d")
    return str(date)


def integers(values: pd.Series) -> bool:
    """Tells step numbers such as 1, 2, 3 from dates such as 20250131."""
    return pd.api.types.is_integer_dtype(values) and bool(
        values.abs().max() < 10**7
    )


def read(data, columns) -> Work:
    """Loads the table and turns text into numbers, dates and labels."""
    source = read_data(data, columns=columns)
    missing = {"ds", "y"}.difference(source.columns)
    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}. Name them with "
            'columns={"your date column": "ds", "your number column": "y"}'
        )
    frame = source.reset_index(drop=True)
    frame.insert(0, ROW, np.arange(1, len(frame) + 1))
    frame = frame.dropna(how="all", subset=source.columns)
    if frame.empty:
        raise ValueError("The table has no rows")
    work = Work(frame, "unique_id" in frame)
    if work.named:
        frame["unique_id"] = _labels(frame["unique_id"])
    frame["unique_id"] = _series_ids(frame)
    _dates(work)
    _numbers(work)
    work.frame = frame.sort_values(KEYS, kind="stable", ignore_index=True)
    return work


def _labels(names: pd.Series) -> pd.Series:
    """Removes outer spaces and the .0 that Excel adds to whole numbers."""
    kind = pd.api.types.infer_dtype(names, skipna=False)
    if kind == "string":
        return names.str.strip()
    if kind == "floating" and (names % 1 == 0).all():
        return names.astype("int64")
    return names


def _dates(work: Work) -> None:
    """Reads every column of timestamps."""
    if integers(work.frame["ds"]):
        return
    days = text.local_days(work.frame["ds"])
    for name in ("ds", "available_at", "known_at"):
        if name in work.frame:
            stamps, note = text.dates(work.frame[name])
            work.frame[name] = _timestamps(stamps.rename(name))
            work.notes += [note] if note else []
    # Release times are moments in UTC, so days next to them stay in UTC.
    released = {"available_at", "known_at"}.intersection(work.frame)
    if days is not None and not released and not days.equals(work.frame["ds"]):
        work.frame["ds"] = days
        work.notes.append("Kept the local days in ds, without the time zone")


def _numbers(work: Work) -> None:
    """Reads the target, and inputs that hold nothing but numbers."""
    frame = work.frame
    values, words, note = text.numbers(frame["y"])
    work.record(frame[words], "text in place of a number")
    frame["y"] = values
    work.notes += [note] if note else []
    for name in frame.columns.difference([ROW, *KEYS, "y"], sort=False):
        if text.looks_numeric(frame[name]):
            frame[name] = text.numbers(frame[name])[0]
            work.notes.append(f"Read {name} as numbers")
