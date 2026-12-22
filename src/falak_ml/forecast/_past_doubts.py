# SPDX-License-Identifier: SUL-1.0
"""Looks for signs that past forecasts were written with later knowledge."""

import numpy as np
import pandas as pd
from scipy import stats

from falak_ml.forecast import _past_rows
from falak_ml.forecast._past_words import plural

_FEWEST = 20
_FEWEST_DATES = 8
# Real inputs in 17 public forecasting tasks left at least 55% unexplained.
_SHARE = 0.2
_RARE = 1e-4
_MOST_DECIMALS = 4
_FARTHEST = 6
# Values are scaled to a spread of one, so this is rounding.
_NO_NEWS = 0.01


def _same(values: pd.Series, actual: pd.Series) -> np.ndarray:
    """Marks numbers that are equal apart from rounding in the file."""
    room = 1e-9 * np.maximum(actual.abs(), 1)
    return ((values - actual).abs() <= room).to_numpy()


def _step(actual: pd.Series) -> float | None:
    """Returns the unit in which the outcomes were written down."""
    for decimals in range(_MOST_DECIMALS + 1):
        if _same(actual.round(decimals), actual).all():
            return 10.0**-decimals
    return None


def _bell(misses: pd.Series) -> float:
    """Extends the shares of small misses to misses of zero.

    Errors that follow a bell curve have shares p1 and p2 at one and two units
    from zero. The logarithm of the curve is a parabola, so its top is p1
    times the cube root of p1 / p2.
    """
    near, next_near = (
        max((misses == size).mean() / 2, 0.5 / len(misses)) for size in (1, 2)
    )
    return near * max(near / next_near, 1) ** (1 / 3)


def _luck(rows: pd.DataFrame, step: float | None) -> float:
    """Estimates how often an honest forecast hits the outcome exactly."""
    if step is None:
        return 0.0
    chance = _bell((rows["error"].abs() / step).round())
    if step == 1:
        # Sales of a few units follow counts with the forecast as their mean.
        mean = rows["forecast"].clip(lower=0).to_numpy()
        counts = stats.poisson.pmf(np.floor(mean), mean).mean()
        chance = max(chance, float(counts))
    return min(chance, 1.0)


def _most_common(rows: pd.DataFrame) -> float:
    """Estimates how often the most common value of an item comes back."""
    outcomes = rows.drop_duplicates(["item", "ds"]).groupby("item")["actual"]
    most = outcomes.agg(lambda values: values.value_counts().iloc[0])
    share = (most - 1) / (outcomes.size() - 1).clip(lower=1)
    return rows["item"].map(share).mean()


def _exact(rows: pd.DataFrame) -> str | None:
    """Finds forecasts that equal the outcome more often than luck allows."""
    whole = len(rows)
    step = _step(rows["actual"])
    if step is not None:
        # A forecast of 10.3 can't equal a count, and a closed shop sells 0.
        near = (rows["forecast"] / step).round() * step
        rows = rows[_same(rows["forecast"], near) & (rows["forecast"] != 0)]
    if len(rows) < _FEWEST:
        return None
    actual = rows["actual"]
    share = _same(rows["forecast"], actual).mean()
    usual = max(
        _luck(rows, step),
        _most_common(rows),
        *(_same(rows[name], actual).mean() for name in ("last", "season")),
    )
    limit = min(1.25 * usual + (0.02 if usual < 0.01 else 0.05), 1.0)
    count = round(share * len(rows))
    rare = stats.binom.sf(count - 1, len(rows), max(usual, 1e-3)) < _RARE
    if share < limit or not rare:
        return None
    copies = plural(count, "forecast")
    return (
        f"{copies} of {whole:,} equal the actual value "
        "exactly, more than luck explains"
    )


def _too_close(rows: pd.DataFrame) -> str | None:
    """Finds errors far below those of the best simple guess for each item."""
    items = rows["item"]
    known = rows.dropna(subset="trend")
    enough = known.groupby("item")["origin"].nunique() >= _FEWEST_DATES
    rows = rows[items.isin(enough.index[enough])]
    if len(rows) < _FEWEST:
        return None
    misses = pd.DataFrame(
        {
            name: (rows[name] - rows["actual"]).abs()
            for name in _past_rows.GUESSES
        }
    )
    best = misses.groupby(rows["item"]).mean().min(axis=1)
    own = rows["error"].abs().groupby(rows["item"]).mean()
    if not best.sum() > 0:
        return None
    share = own.sum() / best.sum()
    if share >= _SHARE:
        return None
    return (
        f"the errors are only {share:.0%} of those of the best simple guess, "
        "closer than real forecasts usually get"
    )


def _left(values: np.ndarray, cause: np.ndarray, known: np.ndarray) -> float:
    """Returns the share of the news in the values that a cause leaves open.

    News is what a straight line through the known values can't explain.
    """
    both = np.column_stack([values, cause])
    news = both - known @ np.linalg.lstsq(known, both, rcond=None)[0]
    if (news.std(axis=0) < _NO_NEWS).any():
        return 1.0
    return 1 - np.corrcoef(news.T)[0, 1] ** 2


def _centered(values: pd.Series, items: pd.Series) -> np.ndarray:
    """Removes the usual level and size of each item."""
    groups = values.groupby(items)
    spread = groups.transform("std").replace(0, np.nan)
    return ((values - groups.transform("mean")) / spread).fillna(0).to_numpy()


def _follows(past: _past_rows.Past, rows: pd.DataFrame) -> str | None:
    """Finds forecasts that move with outcomes from after they were made.

    A forecast for three weeks ahead can't know what happens next week. If
    its news, beyond what the simple guesses knew, is the news of next week
    rather than that of its own target, it was made later than it says.
    """
    lookup = _past_rows.lookup_for(past)
    kind = "last" if rows["season"].isna().all() else "season"
    for back in range(1, min(int(rows["ahead"].max()), _FARTHEST + 1)):
        far = rows[rows["place"] - back > rows["last_place"]]
        far = far.dropna(subset=kind)
        place = far["place"].to_numpy() - back
        guess = _past_rows.guess(far, lookup, place, past.calendar.season)
        far = far.assign(between=lookup(far["item"], place), before=guess[kind])
        far = far.dropna(subset=["between", "before"])
        if len(far) < _FEWEST or far["origin"].nunique() < _FEWEST_DATES:
            continue
        scaled = {
            name: _centered(far[name], far["item"])
            for name in ("forecast", "actual", "between", "before", "last")
        }
        known = [scaled["last"], scaled["before"]]
        known = np.column_stack([*known, _centered(far[kind], far["item"])])
        left, usual = (
            _left(scaled["forecast"], scaled[name], known)
            for name in ("between", "actual")
        )
        if left < _SHARE and left < usual / 2:
            when = f"{plural(back, past.calendar.unit)} before the target"
            return (
                f"the forecasts move with the actual value from {when}, which "
                "was not known when they were made"
            )
    return None


def find(past: _past_rows.Past, rows: pd.DataFrame) -> list[str]:
    """Lists the signs of later knowledge in the forecasts of one model."""
    if len(rows) < _FEWEST:
        return []
    found = [_exact(rows), _too_close(rows), _follows(past, rows)]
    return [item for item in found if item]
