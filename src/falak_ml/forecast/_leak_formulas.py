# SPDX-License-Identifier: SUL-1.0
"""Finds inputs computed from several target values, such as averages."""

from collections import abc

import numpy as np

_MOST_SERIES = 50
_WIDEST = 24
_BLOCKS = 10
# Three released targets give the level, slope and bend of a smooth series.
# Five continue two waves added together.
_NEWEST = (5, 4, 3, 2)
# Fewest rows per column of the regression that confirms a match.
_CONFIRMING = 1.5
# Averages, totals and mixes of the target leave nothing. Real inputs in public
# forecasting tasks left almost 4% or more.
_SHARE = 0.03
UNTESTED = "not checked"
_BLOCK_VALUES = {
    "mean": np.add,
    "sum": np.add,
    "highest": np.maximum,
    "lowest": np.minimum,
}


def _rest(columns: np.ndarray, x: np.ndarray) -> float:
    """Returns the variance of x that a regression on columns can't explain."""
    basis, triangle = np.linalg.qr(columns)
    size = np.abs(np.diag(triangle))
    basis = basis[:, size > 1e-9 * size.max()]
    error = x - basis @ (basis.T @ x)
    return error @ error / max(len(x) - basis.shape[1], 1)


def _share(x: np.ndarray, before: np.ndarray, after: np.ndarray) -> float:
    """Returns how much of x stays unknown once later targets are known too.

    One means that earlier targets already explain x, as with an honest lag.
    """
    both = np.column_stack([before, after])
    usual = _rest(before, x)
    if not np.ptp(x) or usual < 1e-10 * x.var():
        return 1.0
    return float(np.sqrt(_rest(both, x) / usual))


def _shifted(values: np.ndarray, offset: int) -> np.ndarray:
    """Moves later values back by offset rows, leaving gaps at the ends."""
    result = np.full(len(values), np.nan)
    if abs(offset) >= len(values):
        return result
    if offset >= 0:
        result[: len(values) - offset] = values[offset:]
    else:
        result[-offset:] = values[:offset]
    return result


class Series:
    """Targets of one series with the time each one was released."""

    def __init__(self, y: np.ndarray, released: np.ndarray, season: int):
        self.y = y
        self.released = released
        phase = np.arange(len(y)) % max(season, 1)
        self.calendar = np.column_stack(
            [np.eye(max(season, 1))[phase], np.linspace(-1, 1, len(y))]
        )

    def _unreleased(self, known: np.ndarray, offset: int) -> bool:
        """Returns whether a target was always released after the input."""
        rows = np.arange(len(self.y))
        rows = rows[(rows + offset >= 0) & (rows + offset < len(rows))]
        return bool(np.all(known[rows] < self.released[rows + offset]))

    def _newest(self, known: np.ndarray, size: int) -> np.ndarray:
        """Returns the newest targets that were out at each known time."""
        # One target can come out long after the ones that follow it.
        released = np.minimum.accumulate(self.released[::-1])[::-1]
        count = np.searchsorted(released, known, side="right")
        row = count[:, None] - np.arange(1, size + 1)
        return np.where(row >= 0, self.y[np.maximum(row, 0)], np.nan)

    def confirm(self, x, known, before, after) -> float:
        """Explains x again with the newest released targets in before."""
        for size in _NEWEST:
            newest = self._newest(known, size)
            full = np.isfinite(newest).all(axis=1)
            old = before[full]
            # The regression can't handle a column that is there twice.
            fresh = [
                column
                for column in newest[full].T
                if not (old.T == column).all(axis=1).any()
            ]
            both = np.column_stack([old, *fresh])
            width = both.shape[1] + after.shape[1]
            if len(both) >= _CONFIRMING * width:
                return _share(x[full], both, after[full])
        return np.nan

    def _explain(self, x, known, before, after, seasons=0) -> float:
        """Returns the share of x that later targets leave unexplained.

        Any targets close to an old value of a smooth series almost give it.
        So a match must hold with the newest released targets in before too.

        Args:
            x: Input in each row.
            known: Time at which each value of x was known.
            before: Columns that may explain an honest input.
            after: Targets that came out later.
            seasons: Columns of before that mark the weekday or season.

        Returns:
            The share, or NaN if there are too few rows to tell.
        """
        if len(x) < 2 * (before.shape[1] + after.shape[1]):
            return np.nan
        share = _share(x, before, after)
        if share >= _SHARE:
            return share
        again = self.confirm(x, known, before, after)
        if np.isnan(again) and seasons:
            # A short history has no room for weekdays as well.
            level = np.column_stack([np.ones(len(x)), before[:, seasons:]])
            again = self.confirm(x, known, level, after)
        return again

    def window(self, x: np.ndarray, known: np.ndarray, width: int) -> tuple:
        """Explains x by the targets around its date.

        Returns:
            The share left unexplained and the latest target that is needed.
        """
        offsets = range(-width, width + 1)
        late = [at for at in offsets if self._unreleased(known, at)]
        if not late:
            return 1.0, 0
        near = {offset: _shifted(self.y, offset) for offset in offsets}
        full = np.isfinite(x) & np.isfinite(sum(near.values()))
        early = [near[at] for at in offsets if at not in late]
        before = np.column_stack([self.calendar, *early])[full]
        after = np.array([near[at][full] for at in late]).T
        seasons = self.calendar.shape[1] - 1
        share = self._explain(x[full], known[full], before, after, seasons)
        if np.isnan(share) or share >= _SHARE:
            return share, 0
        # The fewest later targets that suffice tell how far x looks ahead.
        needed = (
            at
            for count, at in enumerate(late, start=1)
            if _share(x[full], before, after[:, :count]) < _SHARE
        )
        return share, next(needed)

    def blocks(self, x: np.ndarray, known: np.ndarray) -> tuple:
        """Explains an input that keeps one value per week, month or so.

        It can describe its own block or the one before, such as last week.

        Returns:
            The share left unexplained and the latest target that is needed,
            counted from the first day of a block.
        """
        starts = np.flatnonzero(np.append(True, x[1:] != x[:-1]))
        ends = np.append(starts[1:], len(x)) - 1
        length = np.median(ends - starts)
        if len(starts) < _BLOCKS + 2 or length < 1:
            return np.nan, 0
        found = {"last": self.y[ends]}
        for name, reduce in _BLOCK_VALUES.items():
            found[name] = reduce.reduceat(self.y, starts)
        found["mean"] = found["sum"] / (ends - starts + 1)
        return _closest(
            (self._block(x, known, starts, ends, values, back), ahead)
            for back, ahead in ((0, int(length)), (1, -1))
            for values in found.values()
        )

    def _block(self, x, known, starts, ends, values, back: int) -> float:
        """Explains one value per block by the block that many blocks ago."""
        # The first and the last block can be incomplete.
        rows, block = starts[back + 1 : -1], slice(1, len(ends) - 1 - back)
        if not np.all(known[rows] < self.released[ends[block]]):
            return np.nan
        before = np.column_stack([np.ones(len(rows)), values[: -2 - back]])
        return self._explain(x[rows], known[rows], before, values[block, None])


def surprising(series: Series, x, known, ahead: int, most: float) -> bool:
    """Returns whether an input tells more about a target than the past does.

    A smooth series goes on as before, so an old value of it nearly gives the
    next ones. The newest released targets then give them as well.

    Args:
        series: Targets of one series.
        x: Input in each row.
        known: Time at which each value of x was known.
        ahead: Rows from an input to the target that it matches.
        most: Share of the surprise in a target that may stay unexplained.
    """
    row = np.arange(len(x))
    row = row[(row + ahead > 0) & (row + ahead < len(x))]
    row = row[known[row] < series.released[row + ahead]]
    y, last = series.y[row + ahead], series.y[row + ahead - 1]
    before = np.column_stack([np.ones(len(row)), row, last])
    share = series.confirm(y, known[row], before, x[row, None])
    return not share >= most


def _closest(matches: abc.Iterable[tuple]) -> tuple:
    """Returns the match that leaves the smallest share unexplained."""
    return min(matches, key=lambda match: np.nan_to_num(match[0], nan=np.inf))


def _widths(season: int) -> list[int]:
    """Tries wide windows first and narrow ones for short series."""
    return sorted({min(max(season, 7), _WIDEST), 7, 3}, reverse=True)


def _summary(name: str, matches: list[tuple]) -> dict:
    """Sums up the shares and offsets found in each series."""
    checked = [match for match in matches if np.isfinite(match[0])]
    close = [match for match in checked if match[0] < _SHARE]
    if not close and (checked or not matches):
        return {}
    shares, reach = zip(*close or [(np.nan, 0)])
    return {
        "input": name,
        "match": "combines" if close else UNTESTED,
        "periods_ahead": int(np.median(reach)),
        "series": len(close),
        "checked": len(checked),
        "unexplained": float(np.median(shares)),
    }


def _best(series: Series, x, known, season: int) -> tuple:
    """Returns the closest match from windows that fit and from blocks."""
    found = [series.blocks(x, known)]
    for width in _widths(season):
        match = series.window(x, known, width)
        if np.isfinite(match[0]):
            found.append(match)
            break
    return _closest(found)


def search(
    name: str, panel, x: np.ndarray, known: np.ndarray, season: int
) -> dict:
    """Finds the series where targets around a date reproduce an input.

    Args:
        name: Input to check.
        panel: Rows of an even sample of series, sorted by time.
        x: Value of the input in each row.
        known: Time at which each input value counts as known.
        season: Rows per season, or 1 without one.

    Returns:
        One row for the table of findings, or an empty dict. The row says
        UNTESTED when every series had too few rows.
    """
    detailed, matches = panel.detailed(x), []
    chosen = np.linspace(0, panel.count - 1, _MOST_SERIES).astype(int)
    for code in np.unique(chosen):
        if detailed[code] and panel.usual[code] > 0:
            rows = np.flatnonzero(panel.code == code)
            series = Series(panel.y[rows], panel.released[rows], season)
            matches.append(_best(series, x[rows], known[rows], season))
    return _summary(name, matches)
