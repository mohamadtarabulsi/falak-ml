# SPDX-License-Identifier: SUL-1.0
"""Record manual changes to a forecast and check whether they helped."""

# Reuse the calendars of the forecasting functions.
# pylint: disable=protected-access

import numbers
import pathlib

import numpy as np
import pandas as pd

from falak_ml.forecast import _adjustment_report
from falak_ml.forecast import _append_log
from falak_ml.forecast import _log_tables as tables
from falak_ml.forecast import panel
from falak_ml.forecast.data import DataSource, read_data

_KEYS = [*tables.KEYS, "origin"]
_COLUMNS = [*_KEYS, "original", "old", "new", "who", "reason", "late"]


def _text(rows: pd.DataFrame, name: str, given: str | None) -> pd.Series:
    """Takes who or reason from a column, or from the argument."""
    values = rows[name] if name in rows else pd.Series(given, index=rows.index)
    if not all(isinstance(value, str) and value.strip() for value in values):
        raise ValueError(
            f"Say {name} for every change, as {name}=... or in a column"
        )
    return values


def _issued(predictions: pd.DataFrame) -> pd.DataFrame:
    """Reads the untouched forecast, also from one adjusted before."""
    rows = tables.keyed(predictions, "prediction")
    if rows["prediction"].isna().any():
        raise ValueError("Expected a prediction for every series and date")
    origin = rows["ds"].min()
    if "origin" in rows:
        origin = panel._timestamps(rows["origin"])
    original = rows["original"] if "original" in rows else rows["prediction"]
    rows = rows.assign(origin=origin, original=original.astype(float))
    return rows[[*_KEYS, "original"]]


def _current(rows: pd.DataFrame, logged: pd.DataFrame) -> pd.DataFrame:
    """Adds the value after every change logged so far."""
    last = logged.drop_duplicates(_KEYS, keep="last")
    joined = rows.merge(
        last[[*_KEYS, "original", "new"]],
        on=_KEYS,
        how="left",
        suffixes=("", "_logged"),
    )
    moved = joined["new"].notna() & ~np.isclose(
        joined["original"], joined["original_logged"], rtol=1e-9
    )
    if moved.any():
        now, before = joined.loc[moved, ["original", "original_logged"]].iloc[0]
        raise ValueError(
            f"The forecast of {tables.first(joined[moved])} was {before:g} "
            f"when it was adjusted and is now {now:g}. Pass the forecast that "
            "was issued"
        )
    return rows.assign(old=joined["new"].fillna(joined["original"]))


class AdjustmentLog:
    """Remembers who changed a forecast, when, from what to what, and why.

    The untouched forecast is always kept, so that later outcomes show
    whether the changes made it better. The file accepts no edits.
    """

    def __init__(
        self,
        path: str | pathlib.Path,
        *,
        limit: float | None = None,
        freq: str = "D",
        replay: bool = False,
    ):
        """Opens a log, creating the file if it doesn't exist.

        Args:
            path: File on a local disk. Its folder must exist.
            limit: Largest change allowed, as a share of the untouched
                forecast. 0.2 refuses changes of more than 20%.
            freq: Time between dates, such as "W-MON" or "MS". A change made
                after its period has ended doesn't count.
            replay: Count changes to dates that have passed, to check the
                changes of an old spreadsheet. The report then says so.
        """
        if limit is not None and (
            not isinstance(limit, numbers.Real)
            or isinstance(limit, bool)
            or not limit > 0
        ):
            raise ValueError("limit must be a positive share, such as 0.2")
        self._limit, self._freq, self._replay = limit, freq, bool(replay)
        self._log = _append_log.AppendLog(
            path, "adjustments", "An adjustment log"
        )

    @property
    def changes(self) -> pd.DataFrame:
        """Returns every change in order, with the time it was logged."""
        return self._table(self._log.read())

    def _table(self, log) -> pd.DataFrame:
        """Arranges the entries as one row per changed value."""
        rows = tables.table(log, "changes", _COLUMNS, ("time",))
        numbers_ = {name: float for name in ("original", "old", "new")}
        return rows.drop(columns="entry").astype(numbers_)

    def apply(
        self,
        predictions: DataSource,
        changes: DataSource | None = None,
        *,
        who: str | None = None,
        reason: str | None = None,
    ) -> pd.DataFrame:
        """Logs changes and returns the forecast with every change applied.

        Args:
            predictions: Point forecasts with ds, prediction and, for several
                series, unique_id. Pass the untouched forecast or the result
                of an earlier call.
            changes: Rows with ds, unique_id and new, the value to use. A
                column who or reason replaces the argument. Without changes,
                the ones logged before are applied again.
            who: Person who makes the changes.
            reason: Why, in a few words. Use the same words for the same
                reason, so that the report can compare them.

        Returns:
            A copy of predictions. prediction holds the current value,
            original the untouched one, and adjusted says which rows were
            changed. lower and upper move by the same amount.

        Raises:
            ValueError: A change without a name, reason or matching forecast,
                or one above the limit. Nothing is logged then.
        """
        issued = _issued(predictions)
        if changes is not None:
            wanted = self._wanted(issued, changes, who, reason)
            self._log.add(lambda log: self._entries(log, issued, wanted))
        final = _current(issued, self.changes)
        result = read_data(predictions).copy()
        moved = final["old"].to_numpy() - result["prediction"].to_numpy(float)
        for name in {"lower", "upper"}.intersection(result):
            result[name] = result[name] + moved
        return result.assign(
            prediction=final["old"].to_numpy(),
            original=final["original"].to_numpy(),
            adjusted=(final["old"] != final["original"]).to_numpy(),
        )

    def _wanted(self, issued, changes, who, reason) -> pd.DataFrame:
        """Checks the requested values against the forecast they change."""
        rows = tables.keyed(changes, "new")
        empty = rows[rows["new"].isna()]
        if len(empty):
            raise ValueError(f"No new value for {tables.first(empty)}")
        rows = rows.assign(
            who=_text(rows, "who", who), reason=_text(rows, "reason", reason)
        )
        rows = rows[[*tables.KEYS, "new", "who", "reason"]].merge(
            issued, on=tables.KEYS, how="left"
        )
        unknown = rows[rows["original"].isna()]
        if len(unknown):
            raise ValueError(
                f"No forecast to change for {tables.first(unknown)}"
            )
        self._check_limit(rows)
        self._check_spacing(issued["ds"])
        return rows

    def _check_limit(self, rows) -> None:
        """Refuses changes that are too large."""
        if self._limit is None:
            return
        size = (rows["new"] - rows["original"]).abs()
        above = rows[size > self._limit * rows["original"].abs() * (1 + 1e-9)]
        if len(above):
            old, new = above[["original", "new"]].iloc[0]
            raise ValueError(
                f"{tables.first(above[:1])} would change from {old:g} to "
                f"{new:g}, more than the limit of {self._limit:.0%}"
            )

    def _check_spacing(self, dates) -> None:
        """Catches a forgotten freq, which would call every change late."""
        dates = np.sort(dates.unique())
        step = panel._calendar(pd.Timestamp(dates[0]), 2, self._freq)
        if len(dates) > 1 and np.diff(dates).min() > step[1] - step[0]:
            raise ValueError(
                f"The dates are further apart than freq={self._freq!r}. Open "
                'the log with the right freq, such as "W-MON" or "MS"'
            )

    def _entries(self, log, issued, wanted):
        """Builds the entry, leaving out values that don't change."""
        now = _current(issued, self._table(log))
        rows = wanted.merge(now[[*_KEYS, "old"]], on=_KEYS)
        rows = rows[rows["new"] != rows["old"]]
        if rows.empty:
            return []
        rows = rows.assign(late=tables.ended(rows["ds"], self._freq))
        return [
            {
                "kind": "changes",
                "time": _append_log.now(),
                "rows": tables.listed(rows[_COLUMNS]),
            }
        ]

    def report(
        self, outcomes: DataSource, *, confidence: float = 0.95
    ) -> _adjustment_report.AdjustmentReport:
        """Compares every change with the outcome and the untouched forecast.

        Args:
            outcomes: Rows with ds, y and, for several series, unique_id. Rows
                without a change are ignored.
            confidence: Level for saying that changes helped or hurt.
        """
        return _adjustment_report.build(
            self.changes,
            tables.keyed(outcomes, "y"),
            replay=self._replay,
            confidence=confidence,
        )
