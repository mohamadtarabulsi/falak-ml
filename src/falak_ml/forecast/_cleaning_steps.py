# SPDX-License-Identifier: SUL-1.0
"""Apply the repairs of clean_data one after another."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _calendar_guess as calendar
from falak_ml.forecast import _cleaning_added as added
from falak_ml.forecast import _cleaning_late as reports
from falak_ml.forecast import _fault_rules as rules
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _stock_rules as stocks
from falak_ml.forecast._cleaning_work import day, integers, KEYS, ROW, STOCK
from falak_ml.forecast._cleaning_work import Work

_COMBINE = ("sum", "mean", "last", "first", "min", "max")
_MOST = 0.02
# Share of rows that may repeat a label that is meant for one row each.
_ALIKE = 0.05
# A last value under this part of all others, after this many, is questioned.
_FALLEN = 0.7
_FEWEST = 12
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
    "stockouts": (
        "zero in a run that looks like an empty shelf",
        "{count} zeros, first on {start}, in long runs although it sells "
        "nearly every time. It was probably out of stock. Pass the stock "
        "column to be sure",
    ),
    "stuck": (
        "value repeated far longer than usual",
        "{value:g} repeats from {start} on far longer than usual",
    ),
}


def told_apart(rows: pd.DataFrame) -> bool:
    """Tells whether an equal row is a copy rather than another sale.

    It is one if a column such as an order ID separates the other rows, or if
    each series has one amount per date. In a list where every row says 1, two
    equal rows are two sales.
    """
    single = rows.drop_duplicates()
    rest = single.drop(columns=KEYS)
    if any(rest[name].duplicated().mean() <= _ALIKE for name in rest):
        return True
    if single.duplicated(KEYS).mean() > _ALIKE:
        return False
    common = single["y"].value_counts(normalize=True)
    events = common.max() >= 1 - _ALIKE and common.index[0] != 0
    return not events or len(rows) - len(single) <= _ALIKE * len(rows)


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
    if method is None and empty is not None:
        # A value for periods without rows only suits amounts that add up.
        method = "sum"
    if method is not None:
        freq = _reduce(work, freq, _method(method))
        if empty is not None:
            added.fill(work, float(empty), freq)
        return freq
    clash = frame.duplicated(KEYS, keep=False)
    if clash.any():
        key, date = frame.loc[clash, KEYS].iloc[0]
        count = int((frame[KEYS] == [key, date]).all(axis=1).sum())
        raise ValueError(
            f"{key} has {count} rows for {day(date)}. Pass "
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
    special = {"available_at": "max", STOCK: "min"}
    how |= {name: special[name] for name in others.intersection([*special])}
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
    work.notes += calendar.closing(raw, labels, freq)
    first, last = labels.min(), labels.max()
    for outer, date, word in ((cut[0], first, "first"), (cut[1], last, "last")):
        if outer:
            gone = work.frame["ds"] == date
            _leave_out(work, gone, f"{word} period, which is not complete")
    if method == "sum" and _frequencies.spacing(freq) > pd.Timedelta(1, "D"):
        late = reports.cut_off(frame, labels, freq)
        last = late.reindex(work.frame["unique_id"]).set_axis(work.frame.index)
        gone = last.eq(work.frame["ds"])
        _leave_out(work, gone, "last period of a series that ends within it")
    return freq


def _leave_out(work: Work, gone: pd.Series, reason: str) -> None:
    """Removes the rows of a period that hold a value."""
    gone = gone & work.frame["y"].notna()
    if not gone.any():
        return
    work.record(work.frame[gone], reason, "removed")
    work.frame = work.frame[~gone].reset_index(drop=True)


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
    codes, cycle = work.codes, calendar.cycle(work.freq)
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
    nothing = rules.zeros(values, groups, cycle)
    _blank(work, nothing, "zeros", chosen)
    _blank(work, rules.stuck(values, groups), "stuck", chosen)
    if STOCK not in work.frame:
        _guess_empty(work, values, groups, nothing, chosen)
    work.doubt(
        rules.lone(np.where(slips != 0, np.nan, values), groups),
        "{value:,.10g} on {start} is more than "
        f"{rules.LONE} times any other value. Blank it if it is a mistake",
    )
    _inputs(work, groups)
    _copies(work)


def _guess_empty(work, values, groups, told, chosen) -> None:
    """Reports runs of zeros that look like an empty shelf."""
    passed, ending = stocks.likely(values, groups)
    _blank(work, passed & ~told, "stockouts", chosen)
    work.doubt(
        ending,
        "nothing sold since {start}, {count} values in a row, although it "
        "used to sell nearly every time. It is out of stock or no longer sold",
    )


def mark_stock(work: Work, name: str | None) -> None:
    """Notes for each row whether anything was left on the shelf."""
    if name is None:
        return
    if name not in work.frame:
        names = sorted(map(str, work.frame.columns.difference([ROW])))
        raise ValueError(f"No column {name!r} for stock. Columns: {names}")
    work.frame[STOCK] = stocks.read(work.frame[name])


def empty_shelves(work: Work) -> None:
    """Blanks periods without any stock, when a zero says nothing."""
    frame = work.frame
    if STOCK not in frame:
        return
    empty = (frame[STOCK] == 0).to_numpy()
    odd = stocks.untracked((frame["y"] > 0).to_numpy(), empty, work.codes)
    work.doubt(
        odd & empty,
        "the stock reads zero in most periods with sales, so it was ignored. "
        "Pass the units left at the end of each period",
    )
    frame[STOCK] = frame[STOCK].mask(odd)
    gone = empty & ~odd & (frame["y"] == 0).to_numpy()
    work.record(frame[gone], "out of stock, so demand is unknown")
    frame["y"] = frame["y"].mask(gone)


def sold_out(work: Work) -> None:
    """Raises sales that stopped because the stock ran out."""
    frame = work.frame
    if STOCK not in frame:
        return
    short = ((frame[STOCK] == 0) & (frame["y"] > 0)).to_numpy()
    if not short.any():
        return
    phase = calendar.places(frame["ds"], work.freq).to_numpy()
    phase = phase % calendar.short_cycle(work.freq)
    found = stocks.demand(frame["y"].to_numpy(), short, work.codes, phase)
    more = found > frame["y"].to_numpy()
    reason = "sold out, raised to the demand to expect of such a period"
    work.record(frame[more], reason, "raised", found[more])
    frame["y"] = found


def _inputs(work: Work, groups: rules.Groups) -> None:
    """Reports codes such as -999 in the other columns."""
    names = work.frame.select_dtypes("number").columns
    for name in names.difference([ROW, STOCK, "ds", "y"], sort=False):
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
        _leave_out(work, running, "last period, which is not over yet")
    else:
        work.doubt(running, "the period {start} is not over yet", "unfinished")
    frame = work.frame
    ahead = frame["y"].notna() & (frame["ds"] > max(now, period))
    work.doubt(ahead, "{count} value{s} dated after today, from {start} on")


def fallen(work: Work) -> None:
    """Questions a last value that is far below every earlier one.

    A week with two days of sales looks like that, and so does a real collapse.
    The step down has to be the largest yet. In simulated series without such an
    end, at most 1 in 200 was questioned.
    """
    if isinstance(work.freq, int):
        return
    rows = work.frame[work.frame["y"].notna()]
    groups = rows.groupby("unique_id")["y"]
    fall = groups.shift() - rows["y"]
    last = rows.index.isin(groups.tail(1).index)
    names = rows["unique_id"][~last]
    earlier = rows["y"][~last].groupby(names)
    falls = fall[~last].groupby(names).max().clip(lower=0)
    ends = rows[last].set_index("unique_id")
    lowest = earlier.min().reindex(ends.index)
    low = (
        (earlier.size().reindex(ends.index) >= _FEWEST)
        & (lowest > 0)
        & (ends["y"] < _FALLEN * lowest)
        & (fall[last].to_numpy() > falls.reindex(ends.index))
    )
    work.doubt(
        work.frame.index.isin(rows.index[last][low.to_numpy()]),
        "the last value, {value:g} on {start}, is far below all earlier ones. "
        "Leave it out if that period was not complete",
    )


def tidy(work: Work) -> int:
    """Restores the columns and counts the most missing periods in a row."""
    frame = work.frame
    names = [ROW, STOCK] if work.named else [ROW, STOCK, "unique_id"]
    work.frame = frame.drop(columns=names, errors="ignore")
    work.frame = work.frame.reset_index(drop=True)
    rows = frame[frame["y"].notna()]
    if rows.empty:
        raise ValueError("No usable values are left in y")
    place = calendar.places(rows["ds"], work.freq)
    groups = place.groupby(rows["unique_id"])
    inside = np.nan_to_num(groups.diff().max()) - 1
    behind = place.max() - groups.max().min()
    return int(max(inside, behind, 0))
