# SPDX-License-Identifier: SUL-1.0
"""Apply the repairs of clean_data one after another."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _calendar_guess as calendar
from falak_ml.forecast import _fault_rules as rules
from falak_ml.forecast import _frequencies
from falak_ml.forecast._cleaning_work import day, integers, KEYS, ROW
from falak_ml.forecast._cleaning_work import Work
from falak_ml.forecast.calendar_lags import seasonal_period

_COMBINE = ("sum", "mean", "last", "first", "min", "max")
_MOST = 0.02
# What to write when a repair is applied, and when it is not.
_WORDS = {
    "codes": (
        "code that stands for a missing value",
        "{value:g} on {start} looks like a code for a missing value",
    ),
    "typos": (
        "value about 100 times or more off the usual level",
        "{value:g} on {start} is about 100 times or more off the usual level",
    ),
    "zeros": (
        "zero in a series that is hardly ever zero",
        "{count} zero{s} from {start} on in a series hardly ever zero. "
        "Keep them if they mean closed. Blank them if they mean no data",
    ),
    "stuck": (
        "value repeated far longer than usual",
        "{value:g} repeats from {start} on far longer than usual",
    ),
}


def drop_duplicates(work: Work, fix: bool) -> None:
    """Keeps the first of several identical rows."""
    frame = work.frame
    again = frame.drop(columns=ROW).duplicated()
    if not again.any():
        return
    if not fix:
        work.doubt(
            again, "{count} row{s} the same as an earlier one", "duplicates"
        )
        return
    work.record(frame[again], "row that repeats an earlier one", "removed")
    work.frame = frame[~again].reset_index(drop=True)


def _method(name: str) -> str:
    """Checks how rows of one period are reduced to one."""
    if name not in _COMBINE:
        raise ValueError(f"combine accepts {_COMBINE}, not {name!r}")
    return name


def combine(work: Work, freq, method: str | None, empty) -> str | int:
    """Reduces rows of one period to one and returns the calendar."""
    frame = work.frame
    if isinstance(freq, (int, np.integer)) or integers(frame["ds"]):
        return 1 if freq is None else int(freq)
    if method is not None:
        freq = _reduce(work, freq, _method(method))
        if empty is not None:
            _dense(work, float(empty), freq)
        return freq
    clash = frame.duplicated(KEYS, keep=False)
    if clash.any():
        key, date = frame.loc[clash, KEYS].iloc[0]
        count = int((frame[KEYS] == [key, date]).all(axis=1).sum())
        raise ValueError(
            f"{key} has {count} different rows for {day(date)}. Pass "
            'combine="sum" to add them up, as for sales, or combine="mean", '
            '"last", "first", "min" or "max"'
        )
    return freq or calendar.usual(frame["ds"], work.codes)


def _reduce(work: Work, freq, method: str) -> str:
    """Combines the target, and keeps the last of every other column."""
    frame = work.frame
    if freq is None:
        days = frame["ds"].dt.normalize()
        single = pd.DataFrame({"code": work.codes, "ds": days})
        single = single.drop_duplicates(ignore_index=True)
        freq = calendar.usual(single["ds"], single["code"].to_numpy())
    raw = frame["ds"]
    labels = calendar.label(raw, freq)
    cut = calendar.partial(raw, labels, freq) if method == "sum" else (0, 0)
    others = frame.columns.difference([*KEYS, "y"], sort=False)
    how = dict.fromkeys(others, "last")
    how |= {name: "max" for name in ("available_at",) if name in frame}
    how |= {ROW: "first", "y": method}
    groups = frame.assign(ds=labels).groupby(KEYS, sort=True)
    result = groups.agg(how)
    if method == "sum":
        # An empty sum is zero, but blanks do not mean that nothing sold.
        result["y"] = groups["y"].sum(min_count=1)
    work.frame = result.reset_index()[frame.columns]
    if len(result) < len(frame):
        work.notes.append(
            f"Combined {len(frame):,} rows into {len(result):,} ({freq}) "
            f"by {method}"
        )
    first, last = labels.min(), labels.max()
    for outer, date, word in ((cut[0], first, "first"), (cut[1], last, "last")):
        if outer:
            _leave_out(work, date, f"{word} period, which is not complete")
    return freq


def _dense(work: Work, fill: float, freq) -> None:
    """Adds a row for every period that a series has none for."""
    frame = work.frame
    offset = _frequencies.rule(freq)
    dates = pd.date_range(frame["ds"].min(), frame["ds"].max(), freq=offset)
    names = frame["unique_id"].unique()
    grid = pd.MultiIndex.from_product([names, dates], names=KEYS)
    dense = frame.set_index(KEYS).reindex(grid).reset_index()
    first = frame.groupby("unique_id")["ds"].min()
    dense = dense[dense["ds"] >= dense["unique_id"].map(first)]
    # Later rows only announce inputs, such as a planned promotion.
    last = frame.loc[frame["y"].notna(), "ds"].max()
    dense = dense[dense[ROW].notna() | (dense["ds"] <= last)]
    absent = dense[ROW].isna()
    others = frame.columns.difference([ROW, *KEYS, "y"], sort=False)
    dense[others] = dense.groupby("unique_id")[others].ffill()
    dense["y"] = dense["y"].mask(absent, fill)
    if absent.any():
        work.notes.append(
            f"Added {int(absent.sum()):,} periods without a row as {fill:g}"
        )
    work.frame = dense[frame.columns].reset_index(drop=True)


def _leave_out(work: Work, date, reason: str) -> None:
    """Removes the rows of one period."""
    gone = (work.frame["ds"] == date) & work.frame["y"].notna()
    work.record(work.frame[gone], reason, "removed")
    work.frame = work.frame[~gone].reset_index(drop=True)


def _cycle(freq) -> int:
    """Returns the rows of a season, or one without a calendar."""
    if isinstance(freq, int):
        return 1
    return seasonal_period(freq)


def _few(mask: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Tells which rows belong to a series with only a few marked rows."""
    marked, size = np.bincount(codes, mask), np.bincount(codes)
    return (marked <= np.maximum(2, _MOST * size))[codes]


def _blank(work: Work, mask, name: str, chosen: tuple[str, ...]) -> None:
    """Empties the marked targets, or reports them if that was not chosen."""
    reason, finding = _WORDS[name]
    if name not in chosen:
        work.doubt(mask, finding, name)
        return
    work.record(work.frame[mask], reason)
    work.frame["y"] = work.frame["y"].mask(mask)


def judge(work: Work, chosen: tuple[str, ...]) -> None:
    """Looks for values that cannot be right."""
    codes, cycle = work.codes, _cycle(work.freq)
    groups = rules.Groups(codes)
    values = work.frame["y"].to_numpy()
    shifts, slips, jumps = rules.powers(values, codes, cycle)
    empty = rules.missing_codes(values, groups, slips)
    _blank(work, empty, "codes", chosen)
    slips[empty] = 0
    few = _few(slips != 0, codes)
    work.doubt(
        jumps,
        "from {start} on, values are more than 30 times larger or smaller "
        "than before. Convert the older ones if the unit changed",
    )
    _units(work, shifts, "units" in chosen)
    _blank(work, (slips != 0) & few, "typos", chosen)
    work.doubt(
        (slips != 0) & ~few,
        "{count} value{s} about 100 times or more off the usual level, "
        "which is too many to blank",
    )
    values = work.frame["y"].to_numpy()
    _blank(work, rules.zeros(values, groups, cycle), "zeros", chosen)
    _blank(work, rules.stuck(values, groups), "stuck", chosen)
    _inputs(work, groups)
    _copies(work)


def _inputs(work: Work, groups: rules.Groups) -> None:
    """Reports codes such as -999 in the other columns."""
    names = work.frame.select_dtypes("number").columns
    for name in names.difference([ROW, "ds", "y"], sort=False):
        values = work.frame[name].to_numpy(dtype=float, na_value=np.nan)
        work.doubt(
            rules.missing_codes(values, groups, np.zeros(len(values))),
            "{column} is {value:g} on {start}, which looks like a code for a "
            "missing value",
            column=name,
        )


def _units(work: Work, shifts: np.ndarray, fix: bool) -> None:
    """Moves older values to the unit of the latest ones."""
    moved = (shifts != 0) & work.frame["y"].fillna(0).ne(0).to_numpy()
    if not moved.any():
        return
    if not fix:
        work.doubt(
            moved,
            "{count} value{s} from {start} on in what looks like another unit",
            "units",
        )
        return
    rows = work.frame[moved]
    new = rows["y"] * 10.0 ** shifts[moved]
    reason = "older value moved to the unit of the latest ones"
    work.record(rows, reason, "rescaled", new)
    work.frame.loc[moved, "y"] = new


def _copies(work: Work) -> None:
    """Reports series whose latest 50 values repeat another series."""
    rows = work.frame.dropna(subset="y").groupby("unique_id").tail(50)
    seen = {}
    for key, group in rows.groupby("unique_id", sort=False):
        if group["y"].nunique() < 20:
            continue
        mark = (tuple(group["ds"]), tuple(group["y"]))
        if mark in seen:
            start, end = group["ds"].iloc[[0, -1]]
            finding = f"its latest {len(group)} values equal {seen[mark]}"
            work.findings.append((key, start, end, len(group), finding, ""))
        seen.setdefault(mark, key)


def finish(work: Work, fix: bool, as_of) -> None:
    """Leaves out a last period that is still running."""
    if isinstance(work.freq, int):
        return
    now = pd.Timestamp.now() if as_of is None else pd.Timestamp(as_of)
    if now.tz is not None:
        now = now.tz_convert(None)
    observed = work.frame["y"].notna()
    dates = work.frame["ds"]
    period = calendar.running(now, work.freq)
    running = observed & (dates == period)
    if running.any() and fix:
        date = dates[running].iloc[0]
        _leave_out(work, date, "last period, which is not over yet")
    else:
        work.doubt(running, "the period {start} is not over yet", "unfinished")
    frame = work.frame
    ahead = frame["y"].notna() & (frame["ds"] > max(now, period))
    work.doubt(ahead, "{count} value{s} dated after today, from {start} on")


def tidy(work: Work) -> int:
    """Restores the columns and counts the most missing periods in a row."""
    frame = work.frame
    names = [ROW] if work.named else [ROW, "unique_id"]
    work.frame = frame.drop(columns=names).reset_index(drop=True)
    rows = frame[frame["y"].notna()]
    if rows.empty:
        raise ValueError("No usable values are left in y")
    place = calendar.places(rows["ds"], work.freq)
    groups = place.groupby(rows["unique_id"])
    inside = np.nan_to_num(groups.diff().max()) - 1
    behind = place.max() - groups.max().min()
    return int(max(inside, behind, 0))
