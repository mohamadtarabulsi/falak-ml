# SPDX-License-Identifier: SUL-1.0
"""Combines outcomes of short periods into the periods of the forecasts."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _past_calendar
from falak_ml.forecast import _past_columns
from falak_ml.forecast import _past_coverage
from falak_ml.forecast import _past_detail
from falak_ml.forecast import _past_faults
from falak_ml.forecast._past_words import plural

METHODS = ("sum", "mean", "last", "first", "min", "max")
_DAY = pd.Timedelta(1, "D")


def check_split(
    known: pd.DataFrame, names: list[str], combine: str | None
) -> None:
    """Stops if a forecast is for the total of several outcomes.

    Args:
        known: Outcomes with item, ds and actual.
        names: Item columns that only the outcomes have.
        combine: How several outcomes become one, if that is known.
    """
    known = known.dropna(subset=["ds", "actual"])
    if not names or not known.duplicated(["item", "ds"]).any():
        return
    split = " and ".join(names)
    text = f"The actuals are split by {split}, and the forecasts are not. "
    if combine is None:
        raise ValueError(f'{text}Pass combine="sum" to add the actuals up')
    if combine in ("last", "first"):
        raise ValueError(
            f'{text}combine="{combine}" would keep only one of them. Add up '
            "the actuals of each date first"
        )


def _reduce(known: pd.DataFrame, keys: list, way: str) -> pd.DataFrame:
    """Turns all outcomes of an item and a period into one."""
    how = {"actual": way, "available": "max", "price": "mean"}
    how = {name: rule for name, rule in how.items() if name in known}
    return known.groupby(keys).agg(how).reset_index()


def _with_zeros(result: pd.DataFrame, covered: np.ndarray) -> pd.DataFrame:
    """Adds a zero for every whole period in which an item sold nothing."""
    empty = covered.copy()
    empty[result["code"], result["place"]] = False
    code, place = np.nonzero(empty)
    zeros = pd.DataFrame({"code": code, "place": place, "actual": 0.0})
    result = result.assign(empty=False)
    result = pd.concat([result, zeros.assign(empty=True)], ignore_index=True)
    if "price" in result:
        result = result.sort_values(["code", "place"], ignore_index=True)
        prices = result.groupby("code")["price"]
        result["price"] = prices.ffill().fillna(prices.bfill())
    return result


def _count_zeros(forecasts, known, unit: str, notes: list[str]) -> None:
    """Says how many forecasts are for a period without outcomes."""
    keys = forecasts[["item", "ds"]].drop_duplicates()
    count = len(keys.merge(known[known.pop("empty")], on=["item", "ds"]))
    if count:
        notes.append(
            f"Counted {plural(count, unit)} in which an item has no actuals "
            "as 0"
        )


def _partial(rows: pd.DataFrame, calendar) -> str:
    """Says how many outcomes are left out, with an example."""
    item, place = rows[["item", "place"]].iloc[-1]
    whose = f"{item} in " if rows["item"].nunique() > 1 else ""
    return (
        f"Left out {len(rows):,} actuals of a {calendar.unit} that they cover "
        f"only in part, such as {whose}the {calendar.unit} "
        f"{calendar.dates[place]:%Y-%m-%d}"
    )


def _check_whole(rows, known, result, calendar) -> None:
    """Stops if the outcomes cover each period of a forecast only in part."""
    place = calendar.ends.searchsorted(known["ds"])
    asked = np.isin(place, calendar.dates.get_indexer(rows["ds"]))
    if result["ds"].isin(rows["ds"]).any():
        return
    if not asked.any():
        _past_detail.check_end(rows, known)
        return
    unit, days = calendar.unit, known.loc[asked, "ds"]
    raise ValueError(
        f"The actuals cover no {unit} of the forecasts in full, since those "
        f"from {days.min():%Y-%m-%d} to {days.max():%Y-%m-%d} are only a part "
        f"of it. Pass a table with whole {unit}s"
    )


def _by_period(
    known: pd.DataFrame, calendar, way: str, notes: list[str]
) -> pd.DataFrame:
    """Reduces the outcomes of each item and whole period to one."""
    place = calendar.ends.searchsorted(known["ds"])
    items, covered = _past_coverage.whole(known, place, calendar)
    known = known.assign(code=items.get_indexer(known["item"]), place=place)
    known = known[known["actual"].notna() & (place < len(calendar.dates))]
    full = covered[known["code"], known["place"]]
    result = _reduce(known[full], ["code", "place"], way)
    note = (
        f"Combined {int(full.sum()):,} actuals into {len(result):,}, one per "
        f"{calendar.unit}, by {way}"
    )
    if calendar.unit in ("week", "period") and len(result):
        last = result["place"].iloc[-1]
        note += f". {calendar.example(last)}"
    notes.append(note)
    if not full.all():
        notes.append(_partial(known[~full], calendar))
    if way == "sum":
        result = _with_zeros(result, covered)
    result["item"] = items[result.pop("code")]
    result["ds"] = calendar.dates[result.pop("place")]
    return result


def _by_date(known: pd.DataFrame, way: str, notes: list[str]) -> pd.DataFrame:
    """Reduces the outcomes of each item and date to one."""
    known = known.sort_values("ds", kind="stable")
    keys = [known["item"], known["ds"].dt.normalize()]
    result = _reduce(known, keys, way)
    notes.append(
        f"Combined {len(known):,} actuals into {len(result):,}, one per date, "
        f"by {way}"
    )
    return result


def _by_day(known: pd.DataFrame, freq: str | None) -> pd.DataFrame:
    """Drops the time of day if the forecasts are for days or more."""
    if freq is None or _frequencies.spacing(freq) < _DAY:
        return known
    return known.assign(ds=known["ds"].dt.normalize())


def _combined(forecasts, known, name, freq: str, way: str, notes):
    """Gives each period of the forecasts one outcome made of many."""
    known = known.sort_values("ds", kind="stable")
    own = _past_detail.calendar(known)
    if _frequencies.spacing(freq) >= _DAY:
        known = _past_faults.drop_cut_days(known, notes)
    known = _by_day(known, freq)
    rows = forecasts[["item", "ds"]].dropna()
    closing = _past_columns.closing(name)
    calendar = _past_calendar.build(rows, known["ds"], 1, freq, None, closing)
    result = _by_period(known, calendar, way, notes)
    _check_whole(rows, known, result, calendar)
    if way == "sum":
        _count_zeros(forecasts, result, calendar.unit, notes)
    unit = calendar.unit
    if str(own).startswith("W") and unit in ("month", "quarter", "year"):
        notes.append(
            f"Each week of the actuals counts in the {unit} of its date, "
            f"although some weeks lie in two {unit}s. That alone can move a "
            f"{unit} by up to a week, so use daily actuals if you have them"
        )
    return result


def fit(
    forecasts: pd.DataFrame,
    known: pd.DataFrame,
    name: str,
    freq: str | None,
    combine: str | None,
    notes: list[str],
) -> tuple[pd.DataFrame, str | None]:
    """Gives every period of the forecasts one outcome.

    Args:
        forecasts: Columns item and ds of every forecast.
        known: Outcomes with item, ds and actual.
        name: Column with the dates of the forecasts.
        freq: Calendar given by the user, or None for that of the forecasts.
        combine: How to turn several outcomes into one, or None to stop if
            that is needed.
        notes: Receives a sentence about what was combined.

    Returns:
        The outcomes with the dates of the forecasts, and the calendar if it
        is certain. Periods that the outcomes of an item cover only in part
        are left out. A sum is zero for a period between two others in which
        the item has no outcome.
    """
    if combine is not None and combine not in METHODS:
        raise ValueError(f"combine accepts {METHODS}, not {combine!r}")
    given, known = freq is not None, known.dropna(subset="ds")
    filled = known.dropna(subset="actual")
    if combine is None:
        _past_detail.check_end(forecasts, filled)
    freq = freq or _past_detail.single(forecasts, filled, name, notes)
    own = freq or _past_detail.calendar(forecasts)
    _past_detail.check(forecasts, filled, own, given=given, combine=combine)
    if combine is None:
        return _by_day(known, own), freq
    own = own or _past_detail.loose(forecasts, filled)
    if own is None:
        return _by_date(filled, combine, notes), freq
    return _combined(forecasts, known, name, own, combine, notes), freq
