# SPDX-License-Identifier: SUL-1.0
"""Tell an empty shelf from a day without demand."""

import numpy as np
import pandas as pd
from scipy import special

from falak_ml.forecast import _fault_rules
from falak_ml.forecast import _messy_text

_IN = ("true", "yes", "y", "in", "in stock", "instock", "available")
_OUT = ("false", "no", "n", "out", "out of stock", "sold out", "unavailable")
# Earlier values behind the usual demand, and the fewest that count.
_RECENT = 8
_LEAST = 4
# A second round uses the raised values, so the usual demand is not too low.
_ROUNDS = 2
_SMALLEST_SPREAD = 0.0025
# A run of zeros is an empty shelf if chance explains fewer than this many.
_FEWEST_RUN = 3
_CHANCE = 0.05
_HISTORY = 30


def read(values: pd.Series) -> np.ndarray:
    """Reads units left or yes and no as 1 in stock, 0 empty, NaN unknown.

    Args:
        values: Units on hand at the end of each period, or a flag.

    Returns:
        One float per row.

    Raises:
        ValueError: If the column holds other words.
    """
    text = values.astype("string").str.strip().str.lower()
    known = {**dict.fromkeys(_IN, 1.0), **dict.fromkeys(_OUT, 0.0)}
    flags = text.map(known).to_numpy(dtype=float, na_value=np.nan)
    blank = (text.isna() | text.isin(["", "nan", "none", "null"])).to_numpy()
    if (np.isfinite(flags) | blank).all():
        return flags
    words = np.isnan(flags) & ~blank
    words &= ~text.str.contains(r"\d", na=False).to_numpy(dtype=bool)
    if words.any():
        raise ValueError(
            f"{values.name} holds {str(values[words].iloc[0])!r}. Use the "
            "units left at the end of each period, or yes and no"
        )
    left = _messy_text.numbers(values.mask(np.isfinite(flags)))[0].to_numpy()
    return np.where(np.isnan(left), flags, (left > 0).astype(float))


def untracked(
    sold: np.ndarray, empty: np.ndarray, codes: np.ndarray
) -> np.ndarray:
    """Marks rows of series that mostly sell while the stock reads zero."""
    selling = np.bincount(codes, sold)
    odd = np.bincount(codes, sold & empty)
    return ((odd > 0.8 * selling) & (odd >= 5))[codes]


def _earlier(values: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Averages the last known values before each row that share its key."""
    data = pd.Series(values)
    seen = data.dropna()
    recent = seen.groupby(keys[seen.index], sort=False)
    means = recent.rolling(_RECENT, min_periods=_LEAST).mean()
    data = pd.Series(means.to_numpy(), means.index.get_level_values(-1))
    filled = data.reindex(range(len(values))).groupby(keys, sort=False).ffill()
    return filled.groupby(keys, sort=False).shift().to_numpy()


def _usual(values, codes, phase) -> np.ndarray:
    """Returns recent demand in the same phase, such as the same weekday."""
    same = _earlier(values, codes * (int(phase.max()) + 1) + phase)
    return np.where(np.isnan(same), _earlier(values, codes), same)


def _spread(full, usual, codes) -> np.ndarray:
    """Returns the squared relative error of the usual demand so far."""
    known = np.isfinite(full - usual)
    miss = pd.Series(np.where(known, (full - usual) ** 2, 0.0))
    size = pd.Series(np.where(known, usual**2, 0.0))
    miss, size = (part.groupby(codes).cumsum() for part in (miss, size))
    share = (miss / size.where(size > 0)).to_numpy()
    # The average of a few values is itself off by a share of the spread.
    return np.clip(share / (1 + 1 / _RECENT), _SMALLEST_SPREAD, None)


def demand(
    sales: np.ndarray, short: np.ndarray, codes: np.ndarray, phase: np.ndarray
) -> np.ndarray:
    """Estimates demand on days that sold out before they were over.

    The sale is the least that was wanted. The estimate is the average
    demand of a day that wants at least as much, under a gamma distribution
    with the mean and the spread of earlier days that did not sell out.

    Args:
        sales: Units sold, sorted by series and date, with NaN for unknown.
        short: Rows where the stock ran out after some sales.
        codes: Series position of each row, in contiguous blocks.
        phase: Position of each row in a short cycle, such as the weekday.

    Returns:
        Sales with the marked rows raised. Rows without enough earlier
        values keep the sale.
    """
    full = np.where(short, np.nan, sales)
    whole = np.nanmax(np.abs(full % 1), initial=0) == 0
    # In whole units, at least 3 means more than 2.5.
    least = np.maximum(sales - (0.5 if whole else 0.0), 0)
    current, spread = full, None
    for _ in range(_ROUNDS):
        usual = _usual(current, codes, phase)
        if spread is None:
            spread = _spread(full, usual, codes)
        shape = 1 / spread
        with np.errstate(divide="ignore", invalid="ignore"):
            bound = least / usual * shape
            raised = usual * (
                special.gammaincc(shape + 1, bound)
                / special.gammaincc(shape, bound)
            )
        raised = np.where(np.isfinite(raised), np.fmax(raised, sales), sales)
        current = np.where(short, raised, full)
    return np.where(short, current, sales)


def likely(
    values: np.ndarray, groups: _fault_rules.Groups
) -> tuple[np.ndarray, np.ndarray]:
    """Marks runs of zeros that chance hardly explains.

    Args:
        values: Targets sorted by series and date.
        groups: The series of each row.

    Returns:
        A mask of runs that were followed by sales, and a mask of runs that
        last until the series ends.
    """
    zero = values == 0
    run = groups.runs(zero)
    length = np.where(run >= 0, np.bincount(run[run >= 0], minlength=1)[run], 0)
    single = zero & (length < _FEWEST_RUN)
    rows = groups.total(~zero | single)
    rate = (groups.total(single) + 1) / (rows + 2)
    # The rate and the number of tries fix how long a run has to be. No
    # verdict waits for more than four values of the run.
    needed = np.log(_CHANCE / np.maximum(groups.place, 1)) / np.log(rate)
    first = zero & (groups.shift(zero, 1) == 0) & (rows >= _HISTORY)
    first &= (needed <= 4) & (length >= np.maximum(needed, _FEWEST_RUN))
    marked = np.isin(run, run[first]) & zero
    last = np.r_[groups.codes[1:] != groups.codes[:-1], True]
    ending = np.isin(run, run[last & zero]) & zero
    return marked & ~ending, marked & ending
