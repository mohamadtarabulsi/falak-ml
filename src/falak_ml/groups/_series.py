# SPDX-License-Identifier: SUL-1.0
"""Describes how each series moves, whatever its size."""

from collections import abc

import numpy as np
import pandas as pd

_DAY = pd.Timedelta(1, "D")
_YEAR = 365.25
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MONTHS = (
    "January February March April May June July August September October "
    "November December"
).split()
HOURS = [f"{hour:02d}:00" for hour in range(24)]
SIZE = "average"
_PEAK = 0.98
# Fewer dates are too few to measure a trait twice.
_ENOUGH = 24
# Least share of the differences between series that must be more than noise.
_STEADY = 0.5


def _step(rows: pd.DataFrame) -> float:
    """Returns the usual number of days between two rows of a series."""
    gaps = rows.groupby("item", sort=False)["time"].diff().dropna()
    return float(gaps.median() / _DAY) if len(gaps) else 1.0


def _cycles(rows: pd.DataFrame) -> list[tuple[list[str], pd.Series]]:
    """Lists the calendar cycles that the history covers at least once."""
    dates, step = rows["time"], _step(rows)
    span = (dates.max() - dates.min()) / _DAY
    found = []
    if step <= 0.5 and span >= 2:
        found.append((HOURS, dates.dt.hour))
    if step <= 1.5 and span >= 14:
        found.append((DAYS, dates.dt.day_of_week))
    if step <= 32 and span >= 0.95 * _YEAR:
        found.append((MONTHS, dates.dt.month - 1))
    return found


def _straightened(rows: pd.DataFrame, table: pd.DataFrame) -> pd.Series:
    """Fits one line per series, notes its rise and returns what is left."""
    groups = rows.groupby("item", sort=False)
    days = (rows["time"] - rows["time"].min()) / _DAY
    centered = days - days.groupby(rows["item"]).transform("mean")
    products = (centered * rows["part"]).groupby(rows["item"]).sum()
    squares = np.square(centered).groupby(rows["item"]).sum()
    slope = (products / squares.where(squares > 0)).fillna(0.0)
    span = (groups["time"].max() - groups["time"].min()) / _DAY
    table["growth"] = slope * span
    line = 1 + centered * rows["item"].map(slope).astype(float)
    return rows["part"] - line * rows["item"].map(groups["part"].mean())


def _shape(
    rest: pd.Series, items: pd.Series, place: pd.Series, names: list[str]
) -> tuple[pd.DataFrame, pd.Series]:
    """Averages each place of a cycle and returns what is left after that."""
    levels = rest.groupby([items, place]).mean()
    keys = pd.MultiIndex.from_arrays([items, place])
    shape = levels.unstack().reindex(columns=range(len(names)))
    shape.columns = names
    return shape, rest - levels.reindex(keys).to_numpy()


def _traits(rows: pd.DataFrame, cycles: abc.Iterable) -> pd.DataFrame:
    """Measures growth, cycles, zeros, swings and spikes of each series."""
    table = pd.DataFrame(index=pd.Index(rows["item"].unique(), name="item"))
    rest = _straightened(rows, table)
    for names, place in cycles:
        shape, rest = _shape(rest, rows["item"], place[rows.index], names)
        table = table.join(shape)
    left = rest.groupby(rows["item"])
    recent = left.cumcount(ascending=False) < left.transform("size") // 8
    table["recent change"] = rest[recent].groupby(rows["item"][recent]).mean()
    table["zeros"] = rows["value"].eq(0).groupby(rows["item"]).mean()
    table["swings"] = left.std()
    limit = rows["item"].map(left.quantile(_PEAK)).astype(float)
    high = rest >= limit
    table["spikes"] = rest[high].groupby(rows["item"][high]).mean()
    return table


def _repeats(one: pd.DataFrame, other: pd.DataFrame) -> float:
    """Returns which share of the differences between series is no noise.

    Args:
        one: Traits measured on half of the dates.
        other: The same traits measured on the other dates.
    """
    ranks = [part.rank() for part in (one, other)]
    first, second = (
        (part - part.mean()).fillna(0.0).to_numpy() for part in ranks
    )
    size = np.sqrt(np.square(first).sum() * np.square(second).sum())
    alike = (first * second).sum() / size if size else 0.0
    # All dates together measure better than half of them (Spearman-Brown).
    return float(2 * alike / (1 + alike)) if alike > 0 else 0.0


def _unsteady(
    rows: pd.DataFrame, cycles: list, runs: abc.Iterable[list[str]]
) -> list[str]:
    """Lists traits that differ between two halves of the same dates.

    Such a trait tells series apart by noise. All traits stay if there are
    too few dates, or if none of them repeats.
    """
    dates = np.sort(rows["time"].unique())
    if rows.groupby("item").size().median() < _ENOUGH:
        return []
    chosen = np.random.default_rng(0).permutation(dates)[: len(dates) // 2]
    side = rows["time"].isin(chosen)
    one, other = (_traits(part, cycles) for part in (rows[side], rows[~side]))
    other = other.reindex(one.index)
    noisy = [
        names for names in runs if _repeats(one[names], other[names]) < _STEADY
    ]
    return sum(noisy, []) if len(noisy) < len(runs) else []


def describe(
    rows: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, str]]:
    """Turns long series into one row of traits per series.

    Every value is first divided by the usual size of its own series, so a
    shop that sells 10 a day can resemble one that sells 10,000.

    Args:
        rows: Columns item, time and value, in time order per item.

    Returns:
        The traits, the names of those that form one shape together, and why
        any of them should be left out.
    """
    rows = rows.dropna(subset=["value"]).copy()
    size = rows["value"].abs().groupby(rows["item"]).mean()
    usual = rows["item"].map(size).astype(float)
    rows["part"] = (rows["value"] / usual.where(usual > 0)).fillna(0.0)
    cycles = _cycles(rows)
    table = _traits(rows, cycles).dropna(axis=1, how="all")
    shapes = {
        f"{names[0]} to {names[-1]}": [name for name in names if name in table]
        for names, _ in cycles
    }
    joined = sum(shapes.values(), [])
    single = [[name] for name in table if name not in joined]
    noisy = _unsteady(rows, cycles, [*shapes.values(), *single])
    apart = dict.fromkeys(
        noisy, "mostly noise, as it changes when half of the dates are left out"
    )
    table[SIZE] = size
    apart[SIZE] = "is the size, which is left out so that shapes count"
    return table, shapes, apart
