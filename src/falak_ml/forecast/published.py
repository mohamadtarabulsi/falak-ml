# SPDX-License-Identifier: SUL-1.0
"""Join figures that are published late and revised afterwards."""

import bisect
from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _messy_text
from falak_ml.forecast import _validation
from falak_ml.forecast.panel import _timestamps

_KEYS = ["unique_id", "ds", "published_at"]


def _versions(
    published: pd.DataFrame, shared: bool
) -> tuple[pd.DataFrame, list[str]]:
    """Checks the table of versions and sorts it by publication time."""
    names = [name for name in published if name not in _KEYS]
    if not names or not {"ds", "published_at"} <= set(published):
        raise ValueError("Expected ds, published_at and at least one value")
    table = pd.DataFrame(
        {
            "unique_id": (
                "" if shared else _messy_text.written(published["unique_id"])
            ),
            "ds": _timestamps(published["ds"]),
            "published_at": _timestamps(published["published_at"]),
        },
        index=published.index,
    )
    if table.duplicated().any():
        raise ValueError("One period has two versions published at once")
    for name in names:
        values = pd.to_numeric(published[name]).astype(float)
        if np.isinf(values).any():
            raise ValueError(f"Expected finite {name} values")
        table[name] = values
    return table.sort_values(["published_at", "ds"], ignore_index=True), names


def _latest(
    versions: pd.DataFrame, name: str, lags: tuple[int, ...]
) -> pd.DataFrame:
    """Lists the newest periods known after each publication."""
    rows, index = [], []
    for _, group in versions.groupby("unique_id", sort=False):
        index.extend(group.index)
        periods: list[int] = []
        values: dict[int, float] = {}
        for period, value in zip(group["ds"].array.asi8, group[name]):
            if period not in values:
                bisect.insort(periods, period)
            values[period] = value
            rows.append(
                [
                    values[periods[-1 - lag]] if lag < len(periods) else np.nan
                    for lag in lags
                ]
            )
    columns = [name if lag == 0 else f"{name}_lag{lag}" for lag in lags]
    states = pd.DataFrame(rows, index, columns)
    return versions[["unique_id", "published_at"]].join(states)


def _check_match(match: str, lags: tuple[int, ...]) -> None:
    """Allows earlier periods only when each row uses the newest one."""
    if match not in ("latest", "date") or (match == "date" and lags != (0,)):
        raise ValueError('Use match="latest", or match="date" without lags')
    if (
        not lags
        or len(set(lags)) < len(lags)
        or not all(isinstance(lag, int) and lag >= 0 for lag in lags)
    ):
        raise ValueError("Expected distinct nonnegative lags")


def _decisions(data: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Dates the earliest forecast of each row, keeping its position."""
    rows = pd.DataFrame({"ds": _timestamps(data["ds"])})
    rows["unique_id"] = data.get("unique_id", pd.Series("", rows.index))
    rows["unique_id"] = _messy_text.written(rows["unique_id"])
    rows = rows.reset_index(drop=True)
    if rows.duplicated().any():
        raise ValueError("Expected one row per series and date")
    rows["decision"] = (
        rows.sort_values("ds").groupby("unique_id")["ds"].shift(horizon - 1)
    )
    rows = rows.dropna(subset="decision").sort_values("decision")
    return rows.reset_index()


def join_published(
    data: pd.DataFrame,
    published: pd.DataFrame,
    *,
    horizon: int = 1,
    match: str = "latest",
    lags: abc.Sequence[int] = (0,),
) -> pd.DataFrame:
    """Adds figures as they were known when each forecast was made.

    Every row uses only versions published before the earliest forecast that
    could predict it, which starts horizon - 1 rows earlier in its series.
    Later revisions never change the row.

    Args:
        data: Forecast table with ds and an optional unique_id. Add future
            rows to use the result for a live forecast.
        published: One row per version with ds, published_at and numeric
            columns. ds is the period a figure describes. Without
            unique_id the figures apply to every series. Empty cells mean
            that a version did not include the figure.
        horizon: Longest forecast that will use the result, in rows.
        match: "latest" uses the newest period known at the time, such as
            last quarter's sales. "date" uses the figure for the row's own
            ds, such as a weather forecast for that day.
        lags: With "latest", how many periods to step back. The columns
            for (0, 1) are sales and sales_lag1.

    Returns:
        The table with one column per figure and lag, and known_at, the
        latest publication used. Rows without a published figure hold NaN
        and no known_at. An existing known_at is kept where it is later.

    Raises:
        ValueError: Missing or repeated columns, invalid times, two versions
            of a period published at once or invalid settings.
    """
    horizon = _validation.positive(horizon, "horizon")
    lags = tuple(lags)
    _check_match(match, lags)
    shared = "unique_id" not in published
    versions, names = _versions(published, shared)
    if not shared and "unique_id" not in data:
        raise ValueError("Published figures by unique_id need it in data too")

    rows = _decisions(data, horizon)
    if shared:
        rows["unique_id"] = ""
    result = data.copy()
    latest = []
    keys = ["unique_id"] + ["ds"] * (match == "date")
    for name in names:
        states = versions.dropna(subset=name)
        if match == "latest":
            states = _latest(states, name, lags)
        else:
            states = states[[*_KEYS, name]]
        # A figure released at the decision itself is too late.
        joined = (
            pd.merge_asof(
                rows,
                states,
                left_on="decision",
                right_on="published_at",
                by=keys,
                allow_exact_matches=False,
            )
            .set_index("index")
            .reindex(pd.RangeIndex(len(data)))
        )
        for column in states.columns.difference(_KEYS, sort=False):
            if column in result:
                raise ValueError(f"{column} is already in data")
            result[column] = joined[column].to_numpy()
        latest.append(joined["published_at"])
    if "known_at" in data:
        known = _timestamps(data["known_at"])
        latest.append(known.set_axis(pd.RangeIndex(len(data))))
    released = pd.concat(latest, axis=1)
    result["known_at"] = (
        released.max(axis=1).where(released.notna().all(axis=1)).to_numpy()
    )
    return result
