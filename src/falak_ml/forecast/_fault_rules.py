# SPDX-License-Identifier: SUL-1.0
"""Find values that cannot be right by comparing them with earlier ones.

Each verdict uses rows that came before, plus at most RUN - 1 later rows, so
a history cut at an older date gives the same verdict. The first few rows of a
series have no past and are judged together. Whether slips are few enough to
blank is decided later, from the whole series.
"""

import dataclasses
import functools

import numpy as np
import pandas as pd

# Rows in a new unit before it counts as a change and not a slip.
RUN = 4
# How many times larger than any other a value has to be to need a look. Fewer
# than 1 in 1,000 clean public series, whole or cut short, hold such a value.
LONE = 4
_ENOUGH = 10
_WIDTH = 13
_ROUNDS = 3
_FEWEST = 30


class Groups:
    """Runs vectorized operations inside each series.

    Attributes:
        codes: Series position of each row, in contiguous blocks.
        place: Position of each row within its series.
    """

    def __init__(self, codes: np.ndarray):
        self.codes = codes
        self.place = pd.Series(codes).groupby(codes).cumcount().to_numpy()

    def _split(self, values):
        return pd.Series(values).groupby(self.codes, sort=False)

    def shift(self, values, count: int) -> np.ndarray:
        """Moves values down, leaving NaN where a series has no such row."""
        return self._split(values).shift(count).to_numpy(dtype=float)

    def total(self, values) -> np.ndarray:
        """Adds up the values before each row."""
        values = np.nan_to_num(np.asarray(values, dtype=float))
        return self._split(values).cumsum().to_numpy() - values

    def highest(self, values) -> np.ndarray:
        """Returns the largest value before each row, or -inf at the start."""
        values = np.asarray(values, dtype=float)
        values = np.nan_to_num(values, nan=-np.inf, posinf=np.inf)
        return (
            self._split(values)
            .cummax()
            .groupby(self.codes)
            .shift(1, fill_value=-np.inf)
            .to_numpy()
        )

    def anywhere(self, mask) -> np.ndarray:
        """Marks every row of a series that has a marked row."""
        return self._split(mask).transform("any").to_numpy()

    def runs(self, mask) -> np.ndarray:
        """Numbers each unbroken run of marked rows, with -1 elsewhere."""
        mask = np.asarray(mask, dtype=bool)
        start = mask & ~(self.shift(mask, 1) == 1)
        return np.where(mask, np.cumsum(start) - 1, -1)

    def level(self, values, width: int) -> np.ndarray:
        """Returns the median of the rows before each one."""
        rolling = self._split(values).rolling(width, min_periods=5)
        before = self.shift(rolling.median().to_numpy(), 1)
        early = pd.Series(np.where(self.place <= width, values, np.nan))
        together = early.groupby(self.codes, sort=False).transform("median")
        return np.where(self.place < width, together, before)


@dataclasses.dataclass(frozen=True, eq=False)
class Scale:
    """Distances from the usual level, counted in powers of ten.

    Attributes:
        logs: Base 10 logarithms, with NaN for values that are not positive.
        groups: The series of each row.
        width: Number of earlier rows that define the usual level.
    """

    logs: np.ndarray
    groups: Groups
    width: int

    @functools.cached_property
    def distance(self) -> np.ndarray:
        """Signed distance of each value from the usual level."""
        return self.logs - self.groups.level(self.logs, self.width)

    def _past(self, size, reduce: str) -> np.ndarray:
        """Summarizes the ordinary distances seen before each row."""
        plain = np.where(size < 1.5, size, np.nan)
        early = self.groups.place < self.width
        opening = pd.Series(np.where(early, plain, np.nan))
        together = opening.groupby(self.groups.codes, sort=False)
        first = together.transform(reduce).to_numpy()
        if reduce == "max":
            return np.where(early, first, self.groups.highest(plain))
        count = self.groups.total(~np.isnan(plain))
        past = self.groups.total(plain) / np.maximum(count, 1)
        return np.where(early, first, past)

    def seen(self, mask) -> np.ndarray:
        """Marks rows that follow a marked row of the same series."""
        first = self.groups.place < self.width
        return (self.groups.total(mask) > 0) | (
            first & self.groups.anywhere(first & mask)
        )

    @functools.cached_property
    def margin(self) -> np.ndarray:
        """Allowed error of a distance around a whole power of ten."""
        usual = self._past(np.abs(self.distance), "mean")
        return 0.12 + np.minimum(2 * usual, 0.15)

    @functools.cached_property
    def power(self) -> np.ndarray:
        """Powers of ten by which a value misses the level, or zero.

        A series that has ever moved tenfold by itself never gets a verdict.
        """
        size = np.abs(self.distance)
        whole = np.round(size)
        exact = (whole >= 2) & (np.abs(size - whole) <= self.margin)
        # A value can be low for many reasons, but far above anything seen
        # so far it counts without an exact power.
        most = np.maximum(1.7, 3 * self._past(size, "max"))
        off = exact | (self.distance > most) | (size > 3.35)
        natural = self.seen((size >= 1) & ~off)
        whole = np.maximum(whole, 2)
        return np.where(off & ~natural, np.sign(self.distance) * whole, 0.0)


def _jumps(scale: Scale) -> tuple[np.ndarray, np.ndarray]:
    """Finds the first lasting move of thirtyfold or more in each series.

    Returns:
        A mask of the rows that open a new level, and the signed distance to
        that level for each row.
    """
    groups, side = scale.groups, np.sign(scale.power)
    ahead = [groups.shift(scale.distance, -step) for step in range(RUN)]
    ahead = np.array(ahead) * side
    lasting = ahead.min(axis=0) > 1.5
    first = lasting & (groups.total(lasting) == 0)
    return first, np.median(ahead, axis=0) * side


def _powers(logs, groups, width) -> tuple[np.ndarray, ...]:
    """Separates lasting changes of unit from single slips."""
    shifts = np.zeros(len(logs))
    for _ in range(_ROUNDS):
        scale = Scale(logs + shifts, groups, width)
        first, size = _jumps(scale)
        whole = np.round(size)
        exact = (np.abs(whole) >= 2) & (np.abs(size - whole) <= scale.margin)
        if not (first & exact).any():
            break
        steps = np.zeros(int(groups.codes[-1]) + 1)
        steps[groups.codes[first & exact]] = whole[first & exact]
        before = groups.total(first) + first == 0
        shifts += np.where(before, steps[groups.codes], 0)
    logs = logs + shifts
    scale = Scale(logs, groups, width)
    slips, first = scale.power, _jumps(scale)[0]
    # A second look keeps the first slips out of the usual level.
    rest = Scale(np.where(slips != 0, np.nan, logs), groups, width)
    slips = np.where(slips != 0, slips, rest.power)
    for step in range(RUN):
        slips[groups.shift(first, step) == 1] = 0
    return shifts, slips, first


def powers(
    values: np.ndarray, codes: np.ndarray, cycle: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Finds values and stretches in the wrong unit.

    Args:
        values: Targets sorted by series and date.
        codes: Series position of each row, in contiguous blocks.
        cycle: Rows per season.

    Returns:
        The power of ten to add to each value so that it matches the latest
        unit of its series, the power by which single values are off, and a
        mask of rows that open a new level no unit explains.
    """
    shifts = np.full(len(values), np.nan)
    slips, jumps = np.zeros((2, len(values)))
    rows = np.flatnonzero(values > 0)
    if len(rows):
        kept = pd.factorize(codes[rows])[0]
        shifts[rows], slips[rows], jumps[rows] = _powers(
            np.log10(values[rows]), Groups(kept), max(_WIDTH, cycle + 6)
        )
    # Zeros and negative values have the unit of the next positive one.
    shifts = pd.Series(shifts).groupby(codes, sort=False).bfill()
    return shifts.fillna(0).to_numpy(), slips, jumps == 1


def nines(values: np.ndarray) -> np.ndarray:
    """Marks numbers such as -99, 999 and 9999.9 that often stand for none."""
    codes = [10**n - 1 for n in range(3, 10)] + [999.9, 9999.9]
    return np.isin(np.abs(values), codes) | (values == -99)


def missing_codes(
    values: np.ndarray, groups: Groups, slips: np.ndarray
) -> np.ndarray:
    """Marks infinities and codes such as -999 that stand for no value.

    Slips do not count as part of the range that a code has to leave.
    """
    coded = nines(values)
    odd = coded | (slips != 0) | ~np.isfinite(values)
    plain = np.where(odd, np.nan, values)
    top, low = groups.highest(plain), -groups.highest(-plain)
    early = groups.place < _WIDTH
    first = pd.Series(np.where(groups.place <= _WIDTH, plain, np.nan))
    first = first.groupby(groups.codes, sort=False)
    top = np.where(early, first.transform("max"), top)
    low = np.where(early, first.transform("min"), low)
    with np.errstate(invalid="ignore"):
        reach = np.maximum(top - low, np.maximum(np.abs(top), np.abs(low)))
        high = values > top + 2 * reach
        outside = high | (values < 0) & ((low >= 0) | (values < low - reach))
    return np.isinf(values) | (coded & outside)


def lone(values: np.ndarray, groups: Groups) -> np.ndarray:
    """Marks a value that is LONE times larger than any other of its series.

    A yearly peak repeats and a promotion fills several rows, so both have
    company. Series with negative values or mostly zeros are left alone. The
    verdict uses the whole series, so it must never change a value.
    """
    seen = np.where(np.isfinite(values), values, np.nan)
    by = pd.Series(seen).groupby(groups.codes, sort=False)
    usual = (by.count() >= _ENOUGH) & (by.min() >= 0) & (by.median() > 0)
    order = np.lexsort((np.nan_to_num(seen, nan=-np.inf), groups.codes))
    last = np.cumsum(by.size()) - 1
    top, second = order[last], order[last - 1]
    mask = np.zeros(len(values), dtype=bool)
    mask[top[usual & (seen[top] > LONE * seen[second])]] = True
    return mask


def _started(run: np.ndarray, verdict: np.ndarray) -> np.ndarray:
    """Extends the verdict on the first row of each run to the whole run."""
    kept = np.unique(run[verdict & (run >= 0)])
    return np.isin(run, kept) & (run >= 0)


def zeros(values: np.ndarray, groups: Groups, cycle: int) -> np.ndarray:
    """Marks runs of zeros in a series that is hardly ever zero.

    A run at the end is left alone, since the series may have stopped.
    """
    zero = values == 0
    run = groups.runs(zero)
    level = groups.level(np.where(values > 0, values, np.nan), _WIDTH)
    rare = groups.total(zero) <= 0.02 * groups.place
    usual = rare & (groups.place >= max(_FEWEST, 4 * cycle)) & (level >= 10)
    for lag in range(1, 5):
        usual &= groups.shift(values, lag * cycle) > 0
    first = zero & (groups.shift(zero, 1) == 0)
    last = np.r_[groups.codes[1:] != groups.codes[:-1], True]
    ending = np.isin(run, run[last & zero])
    return _started(run, first & usual) & ~ending


def stuck(values: np.ndarray, groups: Groups) -> np.ndarray:
    """Marks a long repeat in a series that hardly ever repeats itself.

    Repeats at the highest or lowest value so far may be a natural limit.
    """
    same = values == groups.shift(values, 1)
    run = groups.runs(same)
    count = np.bincount(run[run >= 0], minlength=1)
    length = np.where(run >= 0, count[run] + 1, 1)
    first = same & (groups.shift(same, 1) != 1)
    seldom = groups.highest(np.where(first, length, 1)) <= 3
    top = groups.shift(groups.highest(values), 1)
    low = groups.shift(-groups.highest(-values), 1)
    inside = (values < top) & (values > low) & (values != 0)
    long = (length >= 8) & seldom & inside & (groups.place >= _FEWEST)
    return _started(run, first & long)
