# SPDX-License-Identifier: SUL-1.0
"""Lines up past forecasts, outcomes and what was known at the time."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _past_calendar
from falak_ml.forecast import _past_columns as columns
from falak_ml.forecast._past_words import plural

_KEYS = ["model", "item", "ds"]
GUESSES = ("last", "season", "trend", "drift")
# Stands for a moment at which no outcome was known yet.
_BEFORE = pd.Timestamp("1700-01-01")


@dataclasses.dataclass(frozen=True, eq=False)
class Past:
    """Every scored forecast with its outcome and the simple guesses.

    Attributes:
        rows: One row per forecast that has an outcome. origin is the first
            period that was not over when the forecast was made, and ahead
            counts the periods from there to the target. weight is the price
            of one unit, or one, and loss is the miss times the weight.
        late: Forecasts of each model that were made after the fact.
        calendar: Periods of the table.
        dated: Whether the file says when forecasts were made.
        level: Share of outcomes that the ranges claim to hold, if known.
        priced: Whether errors can be counted in money.
        history: Outcomes by item and period, with the moment they were known.
        notes: Sentences about how the file was read.
    """

    rows: pd.DataFrame
    late: dict[str, int]
    calendar: _past_calendar.Calendar
    dated: bool
    level: float | None
    priced: bool
    history: pd.DataFrame
    notes: tuple[str, ...]


def _day(date: pd.Timestamp) -> str:
    return date.strftime("%Y-%m-%d")


def read_forecasts(
    frame: pd.DataFrame,
    found: columns.Columns,
    notes: list[str],
    written: pd.Series,
) -> pd.DataFrame:
    """Reads one row per forecast, melting several forecast columns."""
    names = found.names
    table = pd.DataFrame(
        {
            "item": columns.labels(frame, found.items),
            "ds": columns.dates(frame, names["date"], notes, written),
        }
    )
    for part in ("made", "available"):
        if part in names:
            table[part] = columns.dates(frame, names[part], notes, written)
    for part in ("actual", "ahead", "lower", "upper", "price"):
        if part in names:
            table[part] = columns.numbers(frame, names[part], notes)
    if isinstance(names["forecast"], str):
        model = columns.labels(
            frame, (names["model"],) if "model" in names else ()
        )
        if "model" not in names:
            model = "forecast"
        table["model"] = model
        table["forecast"] = columns.numbers(frame, names["forecast"], notes)
        return table
    parts = [
        table.assign(model=name, forecast=columns.numbers(frame, name, notes))
        for name in names["forecast"]
    ]
    return pd.concat(parts, ignore_index=True)


def read_actuals(
    frame: pd.DataFrame,
    found: columns.Columns,
    notes: list[str],
    written: pd.Series,
) -> pd.DataFrame:
    """Reads one row per outcome from a table of its own."""
    names = found.names
    table = pd.DataFrame(
        {
            "item": columns.labels(frame, found.items),
            "ds": columns.dates(frame, names["date"], notes, written),
            "actual": columns.numbers(frame, names["actual"], notes),
        }
    )
    if "available" in names:
        table["available"] = columns.dates(
            frame, names["available"], notes, written
        )
    if "price" in names:
        table["price"] = columns.numbers(frame, names["price"], notes)
    return table


def outcomes(table: pd.DataFrame) -> pd.DataFrame:
    """Keeps one outcome per item and period, or says which ones clash."""
    kept = ["item", "ds", "actual"]
    kept += [name for name in ("available", "price") if name in table]
    known = table[kept].dropna(subset=["ds", "actual"])
    known = known.drop_duplicates(["item", "ds", "actual"])
    clash = known.duplicated(["item", "ds"], keep=False)
    if clash.any():
        item, ds = known.loc[clash, ["item", "ds"]].iloc[0]
        raise ValueError(
            f"{item} has several actual values for {_day(ds)}. Put the "
            'actuals in a second table and pass combine="sum" to add them up'
        )
    if known.empty:
        raise ValueError("No row has both a date and an actual value")
    return known.reset_index(drop=True)


def _complete(table: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    """Leaves out rows without a date or a forecast."""
    needed = ["ds", "forecast"]
    needed += [name for name in ("made", "ahead") if name in table]
    full = table[needed].notna().all(axis=1)
    if not full.any():
        raise ValueError(f"No row has a value in all of {needed}")
    if not full.all():
        missing = plural(int((~full).sum()), "row")
        notes.append(f"Left out {missing} without a date or a forecast")
    return table[full].reset_index(drop=True)


def _latest(rows: pd.DataFrame, notes: list[str], dated: bool) -> pd.DataFrame:
    """Keeps the last version of a forecast made in the same period."""
    rows = rows.drop_duplicates([*_KEYS, "made", "forecast"])
    again = rows.duplicated([*_KEYS, "made"], keep=False)
    if again.any():
        row = rows[again].iloc[0]
        advice = (
            "Keep one of them, or name the column that tells them apart with "
            "item= or model="
            if dated
            else "Name the column that says when each one was made with made="
        )
        item, day = row["item"], _day(row["ds"])
        raise ValueError(f"{item} has several forecasts for {day}. {advice}")
    rows = rows.sort_values("made", kind="stable")
    old = rows.duplicated([*_KEYS, "issued"], keep="last")
    if old.any():
        count = plural(int(old.sum()), "row")
        notes.append(
            "Counted only the last of several versions made in the same "
            f"period, which leaves out {count}"
        )
    return rows[~old]


def _timed(rows, calendar, ahead) -> tuple[pd.DataFrame, pd.Series]:
    """Adds the last finished period to each forecast and marks late ones."""
    place = calendar.place(rows["ds"])
    if "made" in rows:
        late = rows["made"] > calendar.ends[place]
        issued = calendar.over(rows["made"])
        return rows.assign(place=place, issued=issued), late
    lead = np.asarray(rows["ahead"] if "ahead" in rows else ahead, dtype=int)
    if np.min(lead) < 1:
        raise ValueError("Count periods ahead from one, for the next period")
    issued = np.maximum(place - lead, -1)
    moments = calendar.ends[np.maximum(issued, 0)] + pd.Timedelta(1, unit="ns")
    made = moments.where(issued >= 0, _BEFORE)
    return (
        rows.assign(place=place, issued=issued, made=made),
        pd.Series(False, rows.index),
    )


def _matched(rows, known, notes) -> pd.DataFrame:
    """Joins the outcomes, leaving out forecasts still waiting for one."""
    kept = [name for name in ("available",) if name in known]
    rows = rows.drop(columns=["actual", *kept], errors="ignore")
    if "price" in known:
        rows = rows.drop(columns="price", errors="ignore")
        kept.append("price")
    joined = rows.merge(
        known[["item", "ds", "actual", *kept]], on=["item", "ds"], how="left"
    )
    waiting = joined["actual"].isna()
    if waiting.all():
        first, second = (
            " on ".join([str(table["item"].iloc[0]), _day(table["ds"].min())])
            for table in (joined, known)
        )
        raise ValueError(
            "No forecast matches an actual value. The forecasts start with "
            f"{first}, the actuals with {second}. Items and dates must be "
            "written alike"
        )
    if waiting.any():
        count = plural(int(waiting.sum()), "forecast")
        notes.append(f"Left out {count} without an actual value")
    return joined[~waiting].reset_index(drop=True)


class _Lookup:
    """Finds the outcome of an item in any period."""

    def __init__(self, known: pd.DataFrame, items: pd.Index, width: int):
        self._items, self._width = items, width
        code = items.get_indexer(known["item"])
        keys = code.astype(np.int64) * width + known["place"].to_numpy()
        order = np.argsort(keys)
        self._keys = keys[order]
        self._values = known["actual"].to_numpy(dtype=float)[order]

    def __call__(self, item: pd.Series, place: np.ndarray) -> np.ndarray:
        code = self._items.get_indexer(item).astype(np.int64)
        inside = (place >= 0) & (place < self._width) & (code >= 0)
        keys = np.where(inside, code * self._width + place, -1)
        found = np.searchsorted(self._keys, keys)
        found = np.minimum(found, len(self._keys) - 1)
        hit = self._keys[found] == keys
        return np.where(hit, self._values[found], np.nan)


def _known(known: pd.DataFrame, calendar) -> pd.DataFrame:
    """Adds the period and the moment from which each outcome was known."""
    place = calendar.place(known["ds"])
    moment = pd.Series(calendar.ends[place], known.index)
    if "available" in known:
        moment = known["available"].fillna(moment)
    return known.assign(place=place, moment=moment.astype("datetime64[ns]"))


def _last_known(rows: pd.DataFrame, known: pd.DataFrame) -> np.ndarray:
    """Returns the latest period with a published outcome, or -1."""
    order = known.sort_values(["moment", "place"], kind="stable")
    newest = order.groupby("item", sort=False)["place"].cummax()
    published = order[["item", "moment"]].assign(newest=newest)
    asked = rows[["item", "made"]].reset_index()
    asked["made"] = asked["made"].astype("datetime64[ns]")
    found = pd.merge_asof(
        asked.sort_values("made", kind="stable"),
        published,
        by="item",
        left_on="made",
        right_on="moment",
        allow_exact_matches=False,
    )
    return found.set_index("index")["newest"].reindex(rows.index).to_numpy()


def guess(past_rows, lookup: _Lookup, place, season: int) -> dict:
    """Makes the simple guesses for a period from what was known.

    Args:
        past_rows: Forecasts with item and last_place.
        lookup: Outcomes by item and period.
        place: Period to guess for each row.
        season: Periods in one cycle.

    Returns:
        The last value, the last value plus its latest change per period, the
        value of the last known season, and that value plus the change since.
    """
    item = past_rows["item"]
    newest = np.nan_to_num(past_rows["last_place"], nan=-1).astype(int)
    last = lookup(item, newest)
    before = lookup(item, newest - 1)
    back = season * np.ceil((place - newest) / season).astype(int)
    cycle = lookup(item, place - back)
    found = {
        "last": last,
        "trend": last + (place - newest) * (last - before),
        "season": cycle,
        "drift": cycle + last - lookup(item, newest - back),
    }
    if season == 1:
        found["season"] = found["drift"] = np.full(len(last), np.nan)
    return found


def lookup_for(past: Past) -> _Lookup:
    """Indexes the outcomes of a prepared table."""
    items = pd.Index(past.history["item"].unique())
    return _Lookup(past.history, items, len(past.calendar.dates))


def prepare(
    table: pd.DataFrame,
    known: pd.DataFrame,
    *,
    ahead: int,
    freq: str | None,
    season: int | None,
    closing: bool | None,
    level: float | None,
    notes: list[str],
) -> Past:
    """Joins forecasts, outcomes and the simple guesses known at the time."""
    table = _complete(table, notes)
    dated = "made" in table
    if not dated and "ahead" not in table:
        periods = plural(ahead, "period")
        notes.append(
            "The file doesn't say when forecasts were made. The simple "
            f"guesses assume {periods} ahead. Set made= or "
            "ahead= if that is wrong"
        )
    both = pd.concat([table[["item", "ds"]], known[["item", "ds"]]])
    most = table["ahead"].max() if "ahead" in table else ahead
    made = table["made"] if dated else None
    calendar = _past_calendar.build(both, made, most, freq, season, closing)
    rows, late = _timed(table, calendar, ahead)
    counts = rows.loc[late, "model"].value_counts().to_dict()
    if late.all():
        raise ValueError(
            "Every forecast was made after its period was over, so none of "
            "them is a forecast. Check the column that says when they were made"
        )
    rows = _latest(rows[~late], notes, dated)
    rows = _matched(rows, known, notes)
    priced = "price" in rows and rows["price"].notna().all()
    known = _known(known, calendar)
    rows["last_place"] = _last_known(rows, known)
    rows["ahead"] = rows["place"] - rows["issued"]
    rows["origin"] = calendar.dates[rows["issued"] + 1]
    past = Past(rows, counts, calendar, dated, level, priced, known, ())
    lookup = lookup_for(past)
    place = rows["place"].to_numpy()
    rows = rows.assign(**guess(rows, lookup, place, calendar.season))
    rows["weight"] = rows["price"] if priced else 1.0
    rows["error"] = rows["forecast"] - rows["actual"]
    rows["loss"] = rows["error"].abs() * rows["weight"]
    return dataclasses.replace(past, rows=rows, notes=tuple(notes))
