# SPDX-License-Identifier: SUL-1.0
"""Explain why a history was rejected and name the tool that accepts it."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies

_KEYS = ["unique_id", "ds"]
_PREPARE = (
    "forecast.prepare_gaps, which drops the rows before the latest first "
    "date of any series"
)


def _inferred(dates: pd.Series) -> str | None:
    """Returns the spacing pandas recognizes across the whole series."""
    if len(dates) < 3:
        return None
    return _frequencies.infer(pd.DatetimeIndex(dates))


def repeated(frame: pd.DataFrame, clock: str | None = None) -> ValueError:
    """Names the first date with several rows and the ways to keep one.

    Args:
        frame: Rows with unique_id and ds.
        clock: Publication column that failed to tell the versions apart.
    """
    copies = frame.groupby(_KEYS, observed=True).size()
    key, date = copies.index[copies > 1][0]
    message = (
        f"Duplicate (unique_id, ds) observations. {copies[key, date]} rows "
        f"for {key} on {date}"
    )
    if clock is not None:
        return ValueError(
            f"{message} with different values and the same {clock}. Give "
            "each version the time it was published. If the rows belong "
            "together, add them up or average them with forecast.clean_data"
        )
    return ValueError(
        f"{message}. Keep one row per date. forecast.clean_data adds up or "
        "averages rows that belong together. For figures that were corrected "
        "later, see docs/published-data.md"
    )


def broken(key: object, dates: pd.Series, grid: pd.DatetimeIndex) -> ValueError:
    """Describes the first date that leaves the requested calendar.

    Args:
        key: ID of the rejected series.
        dates: Its timestamps in ascending order.
        grid: Expected timestamps, with at least as many entries as dates.
    """
    if dates.duplicated().any():
        return repeated(pd.DataFrame({"unique_id": key, "ds": dates}))
    message = f"Expected contiguous observations for {key}"
    spacing = _inferred(dates)
    if spacing is not None:
        # A regular series on another calendar has no gap to fill.
        return ValueError(
            f"{message}. Its timestamps repeat every {spacing}. "
            f'Pass freq="{spacing}"'
        )
    grid = grid[: len(dates)]
    first = grid[int(np.argmax(dates.to_numpy() != grid.to_numpy()))]
    if (grid.day_of_week < 5).any() and (dates.dt.day_of_week < 5).all():
        message += " (for market holidays pass a forecast.trading_calendar)"
    return ValueError(
        f"{message}. No row for {first}. List every gap with "
        "forecast.inspect_gaps. Fill short ones with Predictor(max_gap=...) "
        f"or {_PREPARE}"
    )


def misaligned(
    key: object, date: pd.Timestamp, dates: pd.Series, freq: str
) -> ValueError:
    """Reports a timestamp between the periods of the requested calendar."""
    message = f"{key} has a row at {date}, which is not on freq={freq}"
    spacing = _inferred(dates)
    if spacing is not None:
        message += (
            f'. Its timestamps repeat every {spacing}. Pass freq="{spacing}"'
        )
    return ValueError(message)


def blank(frame: pd.DataFrame) -> ValueError:
    """Locates the earliest missing target."""
    blanks = frame.loc[frame["y"].isna(), _KEYS].sort_values("ds")
    key, date = blanks.iloc[0]
    return ValueError(
        "Expected observed targets throughout history. "
        f"{key} has no y at {date}. See "
        f"forecast.inspect_gaps, Predictor(max_gap=...) and {_PREPARE}"
    )


def released(
    frame: pd.DataFrame, origin: pd.Timestamp | pd.Series = pd.Timestamp.max
) -> None:
    """Requires every y between its own date and the start of the forecast.

    Args:
        frame: Rows with unique_id, ds and available_at.
        origin: Start of the forecast, or one start per row. Omit it if later
            values may still be pending.
    """
    early = frame["available_at"] < frame["ds"]
    late = frame["available_at"] >= origin
    if not (early | late).any():
        return
    wrong = early if early.any() else late
    rows = frame.assign(origin=origin)[wrong].sort_values(["ds", "unique_id"])
    row = rows.iloc[0]
    message = (
        f"Expected ds <= available_at < origin. {row.unique_id} has y for "
        f"{row.ds} with available_at {row.available_at}"
    )
    if not early.any():
        message += (
            f", and the forecast starts at {row.origin}. forecast.fit_delayed "
            "and forecast.backtest_staggered forecast while recent values are "
            "still missing"
        )
    raise ValueError(message)


def uneven(frame: pd.DataFrame) -> ValueError:
    """Separates repeated dates and different ends from other gaps."""
    if frame.duplicated(_KEYS).any():
        return repeated(frame)
    message = (
        "Expected contiguous observations ending together at one "
        "frequency for every series"
    )
    ends = frame.groupby("unique_id")["ds"].max()
    if ends.nunique() > 1:
        message += (
            f". {ends.idxmin()} ends at {ends.min()} and {ends.idxmax()} at "
            f"{ends.max()}. Pass Predictor(keep_ended=True) if a series "
            "stopped for good, or use forecast.StaggeredPredictor"
        )
    return ValueError(message)


def short(
    sizes: pd.Series, horizon: int, windows: int, step: int, reserved: int
) -> ValueError:
    """Names the series that limits validation and settings that work.

    Args:
        sizes: Rows of each series.
        horizon: Periods per forecast.
        windows: Validation windows that were requested.
        step: Periods between two windows.
        reserved: Last rows kept for calibration windows.
    """

    def needed(count):
        return reserved + horizon + (count - 1) * step + 1

    # How many windows fit the shortest and the longest series.
    fewest, most = (
        min((rows - needed(1)) // step + 1, windows)
        for rows in (sizes.min(), sizes.max())
    )
    apart = (
        f"Predictor(min_history={needed(max(most, 1))}) to keep short series "
        "out of validation and still forecast them"
    )
    if fewest > 0:
        advice = f"windows={fewest}"
        if most == windows:
            advice += f", or {apart}"
    elif most > 0:
        advice = apart if most == windows else f"windows={most} and {apart}"
    else:
        advice = "a shorter horizon"
    share = f", {reserved} of them for calibration_windows" if reserved else ""
    return ValueError(
        "Not enough history for horizon, windows and step. "
        f"{sizes.idxmin()} has {sizes.min()} rows and validation needs "
        f"{needed(windows)}{share}. Use {advice}"
    )


def varying(frame: pd.DataFrame, columns: tuple[str, ...]) -> ValueError:
    """Names the first static column and series with two values."""
    first = frame.groupby("unique_id", sort=False)[list(columns)]
    changed = frame[list(columns)].ne(first.transform("first"))
    name = changed.any().idxmax()
    key, date = frame.loc[changed[name], _KEYS].iloc[0]
    return ValueError(
        f"Static features must be constant within each ID. {name} of {key} "
        f"changes at {date}. Pass a column that varies as known, or as past "
        "if its future values are unknown"
    )


def too_late(
    frame: pd.DataFrame, column: str, origin: pd.Timestamp
) -> ValueError:
    """Names the first row that comes out at the origin or later."""
    rows = frame.loc[frame[column] >= origin].sort_values("ds")
    key, date, stamp = rows.iloc[0][[*_KEYS, column]]
    return ValueError(
        f"{column} must be strictly before origin. The forecast starts at "
        f"{origin}, and the row of {key} for {date} has {column} {stamp}"
    )


def unplanned(names: list[str], known: tuple[str, ...]) -> ValueError:
    """Explains a forecast that lacks the columns planned ahead."""
    return ValueError(
        f"Missing columns: {names}. The model was fitted with "
        f"known={list(known)}, so pass future= with these columns, known_at "
        "and one row per series and date. A column whose future values are "
        "unknown belongs in past"
    )
