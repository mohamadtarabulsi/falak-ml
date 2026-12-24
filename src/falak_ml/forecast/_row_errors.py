# SPDX-License-Identifier: SUL-1.0
"""Name the series and dates that make supplied rows unusable.

A check decides that rows are wrong. These functions only run afterwards, to
say which rows and what to do. Keys are unique_id and ds after normalizing.
"""

from collections import abc
import math

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies

_KEYS = ["unique_id", "ds"]
_SHOWN = 3
_UNITS = (("D", "day"), ("h", "hour"), ("min", "minute"), ("s", "second"))


def date(value: object) -> str:
    """Writes a date or an integer period, without the time at midnight."""
    if isinstance(value, np.datetime64):
        value = pd.Timestamp(value)
    return str(value).removesuffix(" 00:00:00")


def names(ids: abc.Iterable[str]) -> str:
    """Lists up to three names in order and counts the others."""
    ids = sorted(set(ids))
    more = len(ids) - _SHOWN
    text = ", ".join(ids[:_SHOWN])
    return f"{text} and {more} more" if more > 0 else text


def rows(frame: pd.DataFrame, series: int = 0) -> str:
    """Lists the dates of up to three series, long runs by their ends.

    Pass the number of series if the frame only holds the first ones.
    """
    groups = list(frame.groupby("unique_id", sort=True)["ds"])
    parts = []
    for key, values in groups[:_SHOWN]:
        dates = [date(value) for value in np.unique(values)]
        text = " and ".join(dates)
        if len(dates) > 2:
            text = f"{dates[0]} to {dates[-1]} ({len(dates)} rows)"
        parts.append(f"{key} on {text}")
    more = max(series, len(groups)) - _SHOWN
    if more > 0:
        parts.append(f"{more} more series")
    return ", ".join(parts)


def _count(number, word: str) -> str:
    return f"{number} {word}" if number == 1 else f"{number} {word}s"


def _span(gap) -> str:
    """Writes a time difference in the largest unit that divides it."""
    if not isinstance(gap, np.timedelta64):
        return _count(gap, "period")
    gap = pd.Timedelta(gap)
    for unit, word in _UNITS:
        count, rest = divmod(gap, pd.Timedelta(1, unit))
        if not rest:
            return _count(count, word)
    return str(gap)


def _utc(supplied: pd.DataFrame, expected: pd.DataFrame) -> str:
    """Explains a time of day that no forecast date has."""
    if not pd.api.types.is_datetime64_any_dtype(supplied["ds"]):
        return ""
    if set(supplied["ds"].dt.time) & set(expected["ds"].dt.time):
        return ""
    return (
        " Dates with a time zone count in UTC. Remove the zone with "
        "ds.dt.tz_localize(None) if your dates are plain calendar days."
    )


def shifted(supplied: pd.DataFrame, expected: pd.DataFrame) -> str | None:
    """Recognizes a complete grid in which every date is off by the same gap."""
    left = supplied.sort_values(_KEYS, ignore_index=True)
    right = expected.sort_values(_KEYS, ignore_index=True)
    if not left["unique_id"].equals(right["unique_id"]):
        return None
    given, wanted = left["ds"].to_numpy(), right["ds"].to_numpy()
    gaps = given - wanted
    if (gaps != gaps[0]).any():
        return None
    word = "later" if given[0] > wanted[0] else "earlier"
    key, start = left.iloc[0]
    needed = right["ds"].iloc[0]
    ids = names(left["unique_id"])
    return (
        f"Every ds of {ids} is {_span(abs(gaps[0]))} {word} than needed. "
        f"{key} starts on {date(start)}, but its first forecast date is "
        f"{date(needed)}." + _utc(supplied, expected)
    )


def _unknown(supplied: pd.DataFrame, expected: pd.DataFrame) -> str | None:
    """Names series without a forecast, and IDs that lost their zeros."""
    known = set(expected["unique_id"])
    unknown = set(supplied["unique_id"]) - known
    if not unknown:
        return None
    text = f"No forecast for series {names(unknown)}. "
    zeros = {key.lstrip("0"): key for key in known if key.startswith("0")}
    lost = sorted(unknown.intersection(zeros))
    if lost:
        return (
            text + f"Is {lost[0]} meant to be {zeros[lost[0]]}? Read IDs as "
            'text to keep leading zeros, with dtype={"unique_id": str}.'
        )
    return text + f"The forecast covers series {names(known)}."


def later(supplied: pd.DataFrame, expected: pd.DataFrame) -> np.ndarray:
    """Marks rows after the last forecast date of their series."""
    last = expected.groupby("unique_id")["ds"].max()
    return (supplied["ds"] > supplied["unique_id"].map(last)).to_numpy()


def absent(known: abc.Sequence[str], appended: bool = False) -> ValueError:
    """Asks for the plan that a model with known features needs.

    Set appended for functions that also read planned rows from the data.
    """
    fields = ", ".join(["unique_id", "ds", *known, "known_at"])
    text = (
        "Expected future rows with known features. Pass future= with the "
        f"columns {fields} for every row of make_future_dataframe"
    )
    if appended:
        text += ", or append these rows to the data with an empty y"
    return ValueError(text)


def short(origin: object, last: object, end: object) -> ValueError:
    """Asks for planned rows up to the last forecast date."""
    return ValueError(
        "Missing known covariates through forecast horizon. The forecast from "
        f"{date(origin)} needs rows until {date(last)}, and the data ends on "
        f"{date(end)}. Append rows with these inputs and an empty y"
    )


def mismatch(
    supplied: pd.DataFrame,
    expected: pd.DataFrame,
    template: str = "make_future_dataframe",
) -> ValueError:
    """Explains why future rows aren't exactly the forecast grid.

    Args:
        supplied: Rows to compare, with normalized keys.
        expected: One row per series and forecast date.
        template: Function that returns the expected rows.
    """
    supplied, expected = supplied[_KEYS], expected[_KEYS]
    message = ["Expected exactly one row per future ID and date."]
    gap = shifted(supplied, expected)
    if gap:
        return ValueError(" ".join([*message, gap]))
    supplied = supplied[~later(supplied, expected)]
    grid = pd.MultiIndex.from_frame(expected)
    index = pd.MultiIndex.from_frame(supplied)
    message.append(_unknown(supplied, expected) or "")
    known = supplied["unique_id"].isin(expected["unique_id"])
    if len(supplied) and not known.any():
        return ValueError(" ".join(message))
    repeated = supplied[index.duplicated()]
    if len(repeated):
        message.append(f"More than one row for {rows(repeated)}.")
    outside = supplied[known & ~index.isin(grid)]
    if len(outside):
        spans = expected.groupby("unique_id")["ds"].agg(["min", "max"])
        key = outside["unique_id"].min()
        whose = "" if (spans == spans.iloc[0]).all(axis=None) else f" of {key}"
        first, last = spans.loc[key]
        message.append(
            f"Not a forecast date: {rows(outside)}. The forecast{whose} runs "
            f"from {date(first)} to {date(last)}." + _utc(outside, expected)
        )
    missing = expected[~grid.isin(index)]
    if len(missing):
        message.append(f"No row for {rows(missing)}.")
    message.append(f"{template} returns exactly the rows needed.")
    return ValueError(" ".join(filter(None, message)))


def unlabeled(frame: pd.DataFrame) -> str:
    """Names rows without y before the last date that has one."""
    seen = frame.loc[frame["y"].notna(), "ds"]
    if seen.empty:
        return "Every y is empty."
    observed = frame.groupby("unique_id", observed=True)["y"].count()
    if not observed.all():
        return f"No y for any row of {names(observed.index[observed == 0])}."
    blanks = frame[frame["y"].isna() & (frame["ds"] <= seen.max())]
    return (
        f"No y for {rows(blanks)}, while other rows have one until "
        f"{date(seen.max())}. Planned rows come after the last y of every "
        "series. For series that end on different dates see "
        "forecast.StaggeredPredictor."
    )


def broken(frame: pd.DataFrame, calendar: pd.Index, together: bool) -> str:
    """Names the rows that keep a panel from being one regular grid.

    Args:
        frame: Unique keys of every row, observed and planned.
        calendar: Regular dates from the first one, one for each date in use.
        together: Whether every series has to start on the first date.

    Returns:
        A sentence, or no text if every series has every date.
    """
    dates = pd.Index(frame["ds"].unique()).sort_values()
    wrong = np.flatnonzero(dates != calendar)
    if len(wrong):
        first = wrong[0]
        text = (
            f"Expected {date(calendar[first])} after "
            f"{date(calendar[first - 1])}, not {date(dates[first])}."
        )
        if isinstance(dates, pd.DatetimeIndex) and len(dates) > 2:
            spacing = _frequencies.infer(dates)
            if spacing is not None:
                return f"{text} All dates repeat with freq {spacing}."
        return text + _utc(frame[frame["ds"] == dates[first]], frame[:1])
    groups = frame.groupby("unique_id", observed=True)["ds"]
    starts = dates[0] if together else groups.min()
    needed = len(dates) - dates.get_indexer(
        pd.Index(np.broadcast_to(starts, groups.ngroups))
    )
    incomplete = groups.size().index[groups.size() < needed]
    if incomplete.empty:
        return ""
    gaps = []
    for key in incomplete[:_SHOWN]:
        own = pd.Index(groups.get_group(key))
        first = dates[0] if together else own.min()
        lost = dates[(dates >= first) & ~dates.isin(own)]
        gaps.append(pd.DataFrame({"unique_id": key, "ds": lost}))
    return f"No row for {rows(pd.concat(gaps), len(incomplete))}."


def misaligned(
    error: ValueError, frame: pd.DataFrame, calendar: pd.Index | None = None
) -> ValueError:
    """Adds the affected rows to a message about a panel's calendar."""
    repeated = frame[frame.duplicated(_KEYS)]
    if len(repeated):
        return ValueError(f"{error}. More than one row for {rows(repeated)}.")
    if calendar is None:
        calendar = pd.Index(frame["ds"].unique()).sort_values()
    detail = broken(frame, calendar, together=False) or unlabeled(frame)
    return ValueError(f"{error}. {detail}")


def late(frame: pd.DataFrame, origins: object) -> ValueError:
    """Names rows published too late for the forecast that needs them.

    Args:
        frame: Keys and known_at of the rows that failed the check.
        origins: First forecast date, or one per row.
    """
    first = frame.assign(_origin=origins).sort_values(_KEYS).iloc[0]
    key, start, release, origin = first[[*_KEYS, "known_at", "_origin"]]
    text = (
        f"known_at must be strictly before origin. {key} on {date(start)} has "
        f"known_at {date(release)}, but its forecast starts on "
        f"{date(origin)}. Use the value known before then."
    )
    if len(frame) > 1:
        text += f" Published too late: {rows(frame)}."
    return ValueError(text)


def starts_late(
    name: str, starts: pd.Series, origin: pd.Timestamp
) -> ValueError:
    """Names an input whose first value comes after a past forecast.

    Args:
        name: The input.
        starts: Date of its first value in each series that starts too late.
        origin: First forecast date.
    """
    key = min(starts.index)
    text = (
        f"The forecast from {date(origin)} can't use {name}, whose first value "
        f"for {key} is on {date(starts[key])}"
    )
    if len(starts) > 1:
        text += f". Too late in {names(starts.index)}"
    return ValueError(f"{text}. Test fewer past dates, or leave {name} out")


def _finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _bad(values: pd.Series, blank: pd.Series) -> pd.Series:
    """Finds fields that aren't finite numbers, or dates for releases."""
    if values.name in ("available_at", "known_at"):
        text = values.astype(object)
        stamps = pd.to_datetime(
            text, errors="coerce", utc=True, format="ISO8601"
        )
        return stamps.isna()
    bad = ~values.map(_finite).astype(bool)
    return bad & ~blank if values.name == "y" else bad


def unreadable(
    error: ValueError, values: pd.Series, keys: abc.Mapping | pd.DataFrame
) -> ValueError:
    """Adds the affected rows to a message about one column."""
    if pd.api.types.infer_dtype(values) == "boolean":
        return ValueError(f"{error}. Turn True and False into 1 and 0")
    keys = pd.DataFrame({key: keys[key] for key in _KEYS})
    blank = values.isna() | values.eq("")
    bad = _bad(values, blank)
    if not bad.any():
        return ValueError(f"{error}. The values have dtype {values.dtype}")
    text = f"{error}. Missing or unreadable for {rows(keys[bad.to_numpy()])}"
    filled = values[bad & ~blank].tolist()
    if filled and repr(filled[0]) not in str(error):
        text += f", such as {filled[0]!r}"
    return ValueError(text)


def other_format(dates: pd.Series, wrong: object) -> str:
    """Says what to do about a date that isn't written the ISO way."""
    if pd.api.types.is_integer_dtype(dates.dtype):
        return (
            ". For integer steps pass freq=1 to Predictor or to a lag table, "
            "or convert them with forecast.StepIndex"
        )
    text = f" such as 2025-01-31, not {wrong!r}"
    if isinstance(wrong, str):
        text += ". forecast.clean_data reads other formats"
    return text


def early(keys: pd.DataFrame, release: pd.Series) -> ValueError:
    """Names values that were published before their own date."""
    wrong = keys.loc[(release < keys["ds"]).to_numpy()]
    return ValueError(
        f"available_at cannot precede ds. It does for {rows(wrong)}"
    )


def reserved_names(
    columns: abc.Sequence, reserved: abc.Container
) -> ValueError:
    """Says which name can't be an input."""
    text = "known must contain distinct covariate names"
    for place, name in enumerate(columns):
        if name in columns[:place]:
            return ValueError(f"{text}, but {name!r} appears twice")
        if isinstance(name, str) and (name in reserved or "_at" == name[-3:]):
            return ValueError(f"{text}. {name!r} is a reserved name")
    return ValueError(f"{text}, not {[*columns]}")
