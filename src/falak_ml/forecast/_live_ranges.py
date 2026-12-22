# SPDX-License-Identifier: SUL-1.0
"""Ranges for live forecasts that correct themselves as outcomes arrive.

Each range starts from the size of recent errors, where the last windows count
most. A series with few errors borrows from the others. Then every hit makes
the next range slightly narrower and every miss makes it wider. Each past
range is rebuilt from what was known when its forecast was issued.
"""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _scaled_errors as scaled
from falak_ml.forecast import _validation

# Series whose typical error at training counts against the live errors.
_TRAINING = 20.0
# Change of the logarithm of the width after one miss at level zero.
_STEP = 0.02
# Smallest change of the width worth a sentence, and the dates it looks at.
_NOTICEABLE = 0.05
_RECENT = 14


@dataclasses.dataclass(frozen=True, eq=False)
class Errors:
    """Errors of the deployed blend by series, window and step ahead.

    Attributes:
        ids: Series in the order of the first axis.
        origins: Start of each window in the order of the second axis.
        values: Actual minus forecast. NaN where no outcome is known.
        published: When each outcome became known, or NaT.
        seeds: Number of windows from validation, before the first live one.
    """

    ids: pd.Index
    origins: pd.DatetimeIndex
    values: np.ndarray
    published: np.ndarray
    seeds: int

    def arrivals(self) -> list[np.ndarray]:
        """Groups outcomes by the first live window that could use them.

        Returns:
            One array of flat positions in values for every live window.
        """
        seen = np.flatnonzero(np.isfinite(self.values))
        published = self.published.ravel()[seen]
        first = np.searchsorted(self.origins, published, side="right")
        first = np.maximum(first, self.seeds)
        order = np.argsort(first, kind="stable")
        windows = np.arange(self.seeds, len(self.origins) + 1)
        cuts = np.searchsorted(first[order], windows)
        return np.split(seen[order], cuts)[1:-1]


def collect(validation: pd.DataFrame, live: pd.DataFrame) -> Errors:
    """Arranges the validation and live rows of the deployed blend."""
    parts = [rows[rows["model"] == "ensemble"] for rows in (validation, live)]
    columns = [
        "unique_id",
        "origin",
        "horizon",
        "prediction",
        "actual",
        "available_at",
    ]
    rows = pd.concat([part[columns] for part in parts if len(part)])
    ids = pd.Index(live["unique_id"].unique())
    rows = rows[rows["unique_id"].isin(ids)]
    window, origins = pd.factorize(rows["origin"], sort=True)
    shape = (len(ids), len(origins), int(rows["horizon"].max()))
    place = ids.get_indexer(rows["unique_id"]), window, rows["horizon"] - 1
    values = np.full(shape, np.nan)
    values[place] = rows["actual"] - rows["prediction"]
    published = np.full(shape, np.datetime64("NaT", "ns"))
    published[place] = rows["available_at"].to_numpy("datetime64[ns]")
    seeds = int((origins < live["origin"].min()).sum())
    return Errors(ids, pd.DatetimeIndex(origins), values, published, seeds)


def _expected(
    total: np.ndarray, summed: np.ndarray, base: np.ndarray, usual: np.ndarray
) -> np.ndarray:
    """Returns the error to expect in one window, by series and step.

    Args:
        total: Weights of the known errors by series and step.
        summed: Weighted sums of their sizes.
        base: Usual change from row to row of each series.
        usual: Mean error at training in units of base, by step.
    """
    common = (summed / base[:, None]).sum(axis=0) + _TRAINING * usual
    common /= total.sum(axis=0) + _TRAINING
    prior = np.maximum(np.multiply.outer(base, common), 1e-9)
    return (summed + scaled.PRIOR * prior) / (total + scaled.PRIOR)


def _training_sizes(
    values: np.ndarray, base: np.ndarray, usual: np.ndarray
) -> np.ndarray:
    """Measures each validation window by the others.

    Nothing came before them, and its own error would make it look normal.
    """
    windows = np.arange(values.shape[1])
    weights = 0.5 ** (
        np.abs(np.subtract.outer(windows, windows)) / scaled.HALF_LIFE
    )
    np.fill_diagonal(weights, 0.0)
    total = np.einsum("vw,nwh->nvh", weights, np.isfinite(values))
    summed = np.einsum("vw,nwh->nvh", weights, np.nan_to_num(np.abs(values)))
    sizes = [
        _expected(total[:, window], summed[:, window], base, usual)
        for window in windows
    ]
    return np.stack(sizes, axis=1)


def _factors(
    ratios: np.ndarray, steps: int, level: float
) -> tuple[float, float]:
    """Returns the lower and upper limits in units of the expected error.

    Args:
        ratios: Known errors in units of what was expected, ascending.
        steps: Steps ahead of one forecast, whose errors move together.
        level: Share of outcomes that the ranges should contain.
    """
    distinct = max(1, len(ratios) * min(steps, scaled.DISTINCT) // steps)
    share = (1 + level) / 2
    place = scaled.place(len(ratios), share, distinct)
    lower, upper = -ratios[-1 - place], ratios[place]
    return (
        -scaled.limited(float(lower), share, distinct),
        scaled.limited(float(upper), share, distinct),
    )


@dataclasses.dataclass(eq=False)
class _Known:
    """What the outcomes known so far say about the next ranges.

    Attributes:
        total: Weights of the known errors by series and step.
        summed: Weighted sums of their sizes.
        shift: Logarithm of the correction from hits and misses.
        ratios: Errors in units of what was expected, ascending.
    """

    total: np.ndarray
    summed: np.ndarray
    shift: np.ndarray
    ratios: np.ndarray

    def fade(self) -> None:
        """Lets every known error count less as one window passes."""
        self.total *= 0.5 ** (1 / scaled.HALF_LIFE)
        self.summed *= 0.5 ** (1 / scaled.HALF_LIFE)

    def add(self, cell, found, age, ratios) -> None:
        """Adds errors that were made some windows ago and are now known."""
        weight = 0.5 ** (age / scaled.HALF_LIFE)
        np.add.at(self.total, cell, weight)
        np.add.at(self.summed, cell, weight * np.abs(found))
        ratios = np.sort(ratios)
        places = np.searchsorted(self.ratios, ratios)
        self.ratios = np.insert(self.ratios, places, ratios)


def offsets(
    errors: Errors, base: np.ndarray, level: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rebuilds what to add to every live forecast, in order of issue.

    Args:
        errors: Past errors with the times at which they became known.
        base: Usual change from row to row of each series.
        level: Share of outcomes that the ranges should contain.

    Returns:
        Lower and upper offsets by series, live window and step ahead.
    """
    values, seeds = errors.values, errors.seeds
    ratios = np.abs(values[:, :seeds]) / base[:, None, None]
    count = np.isfinite(ratios).sum(axis=(0, 1))
    usual = np.nansum(ratios, axis=(0, 1)) / np.maximum(count, 1)
    size = np.empty(values.shape)
    size[:, :seeds] = _training_sizes(values[:, :seeds], base, usual)
    limits = np.full((*values.shape, 2), np.nan)
    known = _Known(*np.zeros((3, len(values), len(usual))), np.empty(0))
    for window, news in enumerate(errors.arrivals(), start=seeds):
        series, past, step = np.array(np.unravel_index(news, values.shape))
        found, cell = values[series, past, step], (series, step)
        known.fade()
        known.add(cell, found, window - past, found / size[series, past, step])
        lower, upper = limits[series, past, step].T
        missed = (found < lower) | (found > upper)
        # Validation windows had no range that could hit or miss.
        change = _STEP * (missed - (1 - level)) * (past >= seeds)
        np.add.at(known.shift, cell, change)
        size[:, window] = _expected(known.total, known.summed, base, usual)
        width = size[:, window] * np.exp(known.shift)
        factors = _factors(known.ratios, len(usual), level)
        limits[:, window] = np.multiply.outer(width, factors)
    return limits[:, seeds:, :, 0], limits[:, seeds:, :, 1]


def issued(
    validation: pd.DataFrame,
    live: pd.DataFrame,
    history: pd.DataFrame,
    level: float,
) -> pd.DataFrame:
    """Adds to each issued forecast the range that belonged to it then.

    Args:
        validation: Validation rows of the predictor, for the first ranges.
        live: Issued forecasts with the outcomes known so far.
        history: Observed rows of every series.
        level: Share of outcomes that the ranges should contain.

    Returns:
        Rows of the blend with lower, upper and, for known outcomes, inside.

    Raises:
        ValueError: If nothing was issued or no validation errors exist.
    """
    level = _validation.levels([level])[0]
    if live.empty:
        raise ValueError("Call predict first, then ask for its ranges")
    if validation.empty:
        raise ValueError(
            "Ranges start from the errors on past dates. Fit the predictor "
            "with windows=5 or more, then start a new LivePredictor."
        )
    live = live[live["model"] == "ensemble"].reset_index(drop=True)
    errors = collect(validation, live)
    before = history[history["ds"] < live["origin"].min()]
    moves = scaled.moves_of(before, errors.ids).to_numpy()
    base = scaled.base_sizes(errors.values[:, : errors.seeds], moves)
    place = (
        errors.ids.get_indexer(live["unique_id"]),
        errors.origins.get_indexer(live["origin"]) - errors.seeds,
        live["horizon"] - 1,
    )
    lower, upper = (side[place] for side in offsets(errors, base, level))
    live["lower"] = live["prediction"] + lower
    live["upper"] = live["prediction"] + upper
    inside = live["actual"].between(live["lower"], live["upper"])
    live["inside"] = inside.astype("boolean").mask(live["actual"].isna())
    return live


def explain(rows: pd.DataFrame, level: float) -> str:
    """Says in plain words how the ranges did and how they changed."""
    known = rows.dropna(subset=["actual"])
    if known.empty:
        return (
            f"No outcome has arrived yet. The {level:.0%} ranges rest on "
            "the errors on past dates."
        )
    hits = int(known["inside"].sum())
    first = (
        f"{hits} of {len(known)} outcomes ({hits / len(known):.0%}) were "
        f"inside their {level:.0%} ranges."
    )
    width = (rows["upper"] - rows["lower"]).groupby(rows["origin"]).median()
    change = width.iloc[-1] / width.iloc[0] - 1
    if abs(change) < _NOTICEABLE:
        return f"{first} Their width has barely changed since the start."
    recent = known[known["ds"].isin(np.sort(known["ds"].unique())[-_RECENT:])]
    missed = 1 - float(recent["inside"].mean())
    reason = _reason(change, missed, 1 - level, recent["ds"].nunique())
    if change >= 1:
        size = f"{change + 1:.1f} times as wide as"
    else:
        word = "wider" if change > 0 else "narrower"
        size = f"{abs(change):.0%} {word} than"
    return f"{first} Ranges are {size} {reason}."


def _reason(change: float, missed: float, planned: float, dates: int) -> str:
    """Names the evidence behind wider or narrower ranges."""
    start = "at the start, because"
    if change > 0 and missed > planned:
        return (
            f"{start} {missed:.0%} of the outcomes on the last {dates} dates "
            f"missed, more than the planned {planned:.0%}"
        )
    size = "larger" if change > 0 else "smaller"
    return f"{start} recent errors were {size} than on past dates"
