# SPDX-License-Identifier: SUL-1.0
"""Combines outcomes of short periods into the periods of the forecasts."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _calendar_guess
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _past_calendar
from falak_ml.forecast import _past_coverage
from falak_ml.forecast._past_words import plural

METHODS = ("sum", "mean", "last", "first", "min", "max")
_DAY = pd.Timedelta(1, "D")


def _calendar(rows: pd.DataFrame) -> str | None:
    """Names the calendar of the dates, if they follow one."""
    keys = rows[["item", "ds"]].dropna().drop_duplicates()
    keys = keys.sort_values(["item", "ds"])
    try:
        return _calendar_guess.usual(keys["ds"], pd.factorize(keys["item"])[0])
    except ValueError:
        return None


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


def _advise(known: pd.DataFrame, freq: str | None, given: bool) -> None:
    """Stops if the periods of forecasts and outcomes differ in length."""
    own = _calendar(known)
    if freq is None or own is None:
        return
    ratio = _frequencies.spacing(freq) / _frequencies.spacing(own)
    if ratio < 2 and (given or ratio > 0.5):
        return
    each, short = (
        _past_calendar.unit(_frequencies.rule(name)) for name in (freq, own)
    )
    text = (
        f"The forecasts have one row per {each} and the actuals one per "
        f"{short}. "
    )
    if ratio < 2:
        raise ValueError(
            f"{text}Add up the forecasts of each {short} first. Pass "
            f'freq="{freq}" if each actual is only for the {each} of its date'
        )
    raise ValueError(
        f'{text}Pass combine="sum" to add the actuals up, as for sales, or '
        f'combine="mean", "last" or "first". Pass freq="{own}" if each '
        f"forecast is only for the {short} of its date"
    )


def _reduce(known: pd.DataFrame, way: str) -> pd.DataFrame:
    """Turns all outcomes of an item and a period into one."""
    how = {"actual": way, "available": "max", "price": "mean"}
    how = {name: rule for name, rule in how.items() if name in known}
    return known.groupby(["code", "place"]).agg(how).reset_index()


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


def _combined(forecasts, known, freq: str, way: str, notes) -> pd.DataFrame:
    """Reduces the outcomes of each period to one."""
    known = known.sort_values("ds", kind="stable")
    if _frequencies.spacing(freq) >= _DAY:
        known = known.assign(ds=known["ds"].dt.normalize())
    rows = forecasts[["item", "ds"]].dropna()
    calendar = _past_calendar.build(rows, known["ds"], 1, freq, None)
    place = calendar.ends.searchsorted(known["ds"])
    items, covered = _past_coverage.whole(known, place, calendar)
    known = known.assign(code=items.get_indexer(known["item"]), place=place)
    known = known[known["actual"].notna() & (place < len(calendar.dates))]
    full = covered[known["code"], known["place"]]
    result = _reduce(known[full], way)
    notes.append(
        f"Combined {int(full.sum()):,} actuals into {len(result):,}, one per "
        f"{calendar.unit}, by {way}"
    )
    if not full.all():
        notes.append(_partial(known[~full], calendar))
    if way == "sum":
        result = _with_zeros(result, covered)
    result["item"] = items[result.pop("code")]
    result["ds"] = calendar.dates[result.pop("place")]
    if way == "sum":
        _count_zeros(forecasts, result, calendar.unit, notes)
    return result


def fit(
    forecasts: pd.DataFrame,
    known: pd.DataFrame,
    freq: str | None,
    combine: str | None,
    notes: list[str],
) -> pd.DataFrame:
    """Gives every period of the forecasts one outcome.

    Args:
        forecasts: Columns item and ds of every forecast.
        known: Outcomes with item, ds and actual.
        freq: Calendar given by the user, or None for that of the forecasts.
        combine: How to turn several outcomes into one, or None to stop if
            that is needed.
        notes: Receives a sentence about what was combined.

    Returns:
        The outcomes with the dates of the forecasts. Periods that the outcomes
        of an item cover only in part are left out. A sum is zero for a period
        between two others in which the item has no outcome.
    """
    given, freq = freq is not None, freq or _calendar(forecasts)
    known = known.dropna(subset="ds")
    if combine is None:
        _advise(known.dropna(subset="actual"), freq, given)
        return known
    if combine not in METHODS:
        raise ValueError(f"combine accepts {METHODS}, not {combine!r}")
    if freq is None or known["actual"].isna().all():
        raise ValueError("Pass freq, since the forecasts follow no calendar")
    return _combined(forecasts, known, freq, combine, notes)
