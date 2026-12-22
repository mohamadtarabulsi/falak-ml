# SPDX-License-Identifier: SUL-1.0
"""Builds the entries of a model trial and arranges its log in tables."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _append_log
from falak_ml.forecast import _log_tables as tables
from falak_ml.forecast import _messy_text
from falak_ml.forecast.data import DataSource, read_data

SIDES = ["live", "candidate"]


def point(data) -> pd.DataFrame:
    """Reads the forecast of one model."""
    rows = tables.keyed(data, "prediction")
    if rows["prediction"].isna().any():
        raise ValueError("Expected a prediction for every series and date")
    if "reference" not in rows:
        rows["reference"] = np.nan
    rows = rows[[*tables.KEYS, "prediction", "reference"]]
    return rows.sort_values(tables.KEYS, ignore_index=True)


def outcome(data) -> pd.DataFrame:
    """Reads released outcomes. A missing one says that none will come."""
    return tables.keyed(data, "y")[[*tables.KEYS, "y"]]


def pair(live: pd.DataFrame, candidate: pd.DataFrame | None) -> pd.DataFrame:
    """Puts both forecasts side by side.

    Without a new forecast the live one stands in. The date then shows no
    gain, so failing on hard dates can't make a model look better.
    """
    rows = live.rename(columns={"prediction": "live"})
    if candidate is None:
        return rows.assign(candidate=rows["live"])
    joined = rows.merge(
        candidate.drop(columns="reference"),
        on=tables.KEYS,
        how="outer",
        indicator=True,
    )
    alone = joined[joined["_merge"] != "both"]
    if len(alone):
        raise ValueError(
            "Both models must forecast the same series and dates. Only one "
            f"covers {tables.first(alone)}"
        )
    joined = joined.rename(columns={"prediction": "candidate"})
    return joined.drop(columns="_merge")


def dates(live: DataSource, candidate: DataSource) -> list[pd.DataFrame]:
    """Pairs the forecasts of every date in the column origin, if there is one.

    Raises:
        ValueError: The models cover different dates, or two dates begin with
            the same period.
    """
    both = [read_data(data) for data in (live, candidate)]
    if not all("origin" in rows for rows in both):
        return [pair(*map(point, both))]
    first, second = (dict(list(rows.groupby("origin"))) for rows in both)
    if first.keys() != second.keys():
        raise ValueError("Both models need the same dates in origin")
    pairs = [pair(point(first[key]), point(second[key])) for key in first]
    if len({rows["ds"].min() for rows in pairs}) < len(pairs):
        raise ValueError("Two dates in origin start with the same ds")
    return pairs


def forecast(rows: pd.DataFrame, freq: str, failed: str | None) -> dict:
    """Builds the entry of one forecast date.

    It is late if the first period has ended, because its outcome could be
    known by then.
    """
    return {
        "kind": "forecast",
        "time": _append_log.now(),
        "late": bool(tables.ended(rows["ds"].iloc[[0]], freq)[0]),
        "failed": failed,
        "rows": tables.listed(rows),
    }


def outcomes(rows: pd.DataFrame) -> dict:
    """Builds the entry of newly released outcomes."""
    return {
        "kind": "outcomes",
        "time": _append_log.now(),
        "rows": tables.listed(rows),
    }


class Ledger:
    """Everything a trial recorded, arranged in tables.

    Attributes:
        rules: Settings fixed by the first entry.
        forecasts: One row per origin, series and date with both forecasts.
        outcomes: One row per series and date.
    """

    def __init__(self, log: list[dict]):
        """Reads the entries of a log."""
        self.rules = log[0]
        numbers = {"live": float, "candidate": float, "reference": float}
        rows = tables.table(
            log,
            "forecast",
            [*tables.KEYS, *numbers],
            ("time", "late", "failed"),
        )
        rows["origin"] = rows.groupby("entry")["ds"].transform("min")
        self.forecasts = rows.astype(numbers)
        self.outcomes = tables.table(
            log, "outcomes", [*tables.KEYS, "y"], ()
        ).astype({"y": float})

    def is_new(self, rows: pd.DataFrame) -> bool:
        """Checks a forecast against the log. The first one for a date counts.

        Raises:
            ValueError: Another forecast or an outcome is already recorded.
        """
        origin = rows["ds"].min()
        before = self.forecasts[self.forecasts["origin"] == origin]
        if len(before):
            keys = before[tables.KEYS].reset_index(drop=True)
            if _messy_text.same_rows(keys, rows[tables.KEYS]) and np.allclose(
                before[SIDES], rows[SIDES], rtol=1e-9
            ):
                return False
            raise ValueError(
                "The log already holds another forecast for "
                f"{tables.short(origin)}. The first one counts and can't be "
                "changed"
            )
        known = rows.merge(self.outcomes[tables.KEYS], on=tables.KEYS)
        if len(known):
            raise ValueError(
                f"The outcome of {tables.first(known)} is already recorded. "
                "Log a forecast before its outcomes"
            )
        return True

    def unseen(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Returns the outcomes that the log doesn't hold yet.

        Raises:
            ValueError: An outcome differs from the recorded one.
        """
        joined = rows.merge(
            self.outcomes.drop(columns="entry"),
            on=tables.KEYS,
            how="left",
            suffixes=("", "_before"),
            indicator=True,
        )
        known = joined["_merge"] == "both"
        same = joined["y"].eq(joined["y_before"]) | (
            joined["y"].isna() & joined["y_before"].isna()
        )
        changed = joined[known & ~same]
        if len(changed):
            before, after = changed[["y_before", "y"]].iloc[0]
            raise ValueError(
                f"The outcome of {tables.first(changed)} was recorded as "
                f"{before:g} and is now {after:g}. A trial keeps the first "
                "value"
            )
        return rows[~known.to_numpy()]

    def results(self) -> pd.DataFrame:
        """Joins every forecast with its outcome.

        Returns:
            The forecasts with actual, and arrived for the entry that brought
            the outcome. Both are missing while an outcome is pending.
        """
        known = self.outcomes.rename(
            columns={"y": "actual", "entry": "arrived"}
        )
        return self.forecasts.merge(known, on=tables.KEYS, how="left")
