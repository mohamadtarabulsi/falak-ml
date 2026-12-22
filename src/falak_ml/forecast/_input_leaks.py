# SPDX-License-Identifier: SUL-1.0
"""Finds inputs that hold an answer before it could have been known."""

from collections import abc
import contextlib
import warnings

import numpy as np
import pandas as pd

from falak_ml.forecast import _callers
from falak_ml.forecast import _leak_formulas
from falak_ml.forecast import _predictor_presets as presets
from falak_ml.forecast import encoders

COLUMNS = [
    "input",
    "match",
    "periods_ahead",
    "series",
    "checked",
    "unexplained",
]
_NEWEST = 400
_MOST_SERIES = 200
_FEWEST = 20
_DETAIL = 10
# Real inputs in 17 public forecasting tasks left at least 55% unexplained.
_SHARE = 0.2
# Blanks explain most misses of a copy, and are rare in the whole input.
_MOST, _RARE = 0.8, 0.25


class LeakageWarning(UserWarning):
    """An input matches answers that were not available at its known time."""


class _Panel:
    """Holds the newest rows of an even sample of series as flat arrays.

    Attributes:
        code: Position of each row's series.
        usual: Mean squared surprise in each series, which is the error of its
            best simple guess from earlier rows. Zero excludes a series.
        moved: Marks targets that differ from the one before and from the one
            a season earlier.
    """

    def __init__(self, history: pd.DataFrame, seasons: abc.Iterable[int]):
        ids = history["unique_id"].unique()
        if len(ids) > _MOST_SERIES:
            chosen = np.linspace(0, len(ids) - 1, _MOST_SERIES).astype(int)
            history = history[history["unique_id"].isin(ids[chosen])]
        self.rows = history.groupby("unique_id", sort=False).tail(_NEWEST)
        self.code, names = pd.factorize(self.rows["unique_id"])
        self.count = len(names)
        sizes = np.bincount(self.code)
        self._end = np.cumsum(sizes)[self.code]
        self._start = self._end - sizes[self.code]
        self.y = self.rows["y"].to_numpy(dtype=float)
        self.released = self._opened(self.rows["available_at"])
        self.usual = self._surprise(seasons)
        self.moved = self._differs(1)
        if seasons:
            self.moved &= self._differs(min(seasons))

    def _opened(self, times: pd.Series) -> np.ndarray:
        """Moves releases to the start of their period, as hours vary."""
        dates = np.unique(self.rows["ds"].to_numpy())
        times = times.to_numpy().astype(dates.dtype)
        return dates[np.searchsorted(dates, times, side="right") - 1]

    def _sum(self, code: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Totals the values of each series."""
        return np.bincount(code, values, self.count)

    def _surprise(self, seasons: abc.Iterable[int]) -> np.ndarray:
        """Scores simple guesses, ignoring series driven by a few spikes."""
        rows, y = np.arange(len(self.y)), self.y
        best = np.full(self.count, np.inf)
        spread = np.zeros(self.count)
        for lag in (1, 2, *seasons):
            row = rows[rows - lag >= self._start]
            guess = y[row - lag]
            if lag == 2:
                guess = 2 * y[row - 1] - guess
            code, square = self.code[row], (y[row] - guess) ** 2
            count, total = self._sum(code, None), self._sum(code, square)
            with np.errstate(divide="ignore", invalid="ignore"):
                mean = total / count
                even = total**2 / self._sum(code, square**2)
            better = (count >= _FEWEST) & (mean < best)
            best[better], spread[better] = mean[better], even[better]
        return np.where(spread >= 5, best, 0)

    def _differs(self, lag: int) -> np.ndarray:
        """Marks targets that differ from the one some rows earlier."""
        earlier = np.arange(len(self.y)) - lag
        differs = self.y != self.y[np.maximum(earlier, 0)]
        return differs & (earlier >= self._start)

    def _levels(self, values: np.ndarray) -> np.ndarray:
        """Counts distinct values in each series."""
        return pd.Series(values).groupby(self.code).nunique().to_numpy()

    def detailed(self, x: np.ndarray) -> np.ndarray:
        """Marks series where an input varies enough to describe the target.

        An open or closed flag can explain most of a store's sales, and it
        still can't say how much an open store sells.
        """
        return self._levels(x) >= np.minimum(self._levels(self.y), _DETAIL)

    def issued(self, horizon: int) -> np.ndarray:
        """Returns a time just before each date's longest forecast starts."""
        row = np.arange(len(self.y))
        dates = self.rows["ds"].to_numpy()
        first = np.maximum(row - horizon + 1, self._start)
        return dates[first] - np.timedelta64(1, "ns")

    def unexplained(
        self, x: np.ndarray, known: np.ndarray, ahead: int
    ) -> np.ndarray:
        """Returns the share of each series' surprise that an input misses.

        A series is NaN when it has too few inputs that were known before the
        target was released. The regression also sees the previous target, so
        an input with the upcoming change counts as much as one with the level.
        """
        row, target = self._pairs(known, ahead)
        code = self.code[row]
        count = self._sum(code, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            x, previous, y = (
                values - (self._sum(code, values) / count)[code]
                for values in (x[row], self.y[target - 1], self.y[target])
            )
            # What remains of both after the part the previous target explains.
            x, new_x = self._new(code, previous, x)
            y, new_y = self._new(code, previous, y)
            error = self._sum(code, (y - self._fit(code, x, y)) ** 2) / count
            usual = np.minimum(self.usual, self._sum(code, y**2) / count)
            share = np.sqrt(error / usual)
        usable = (count >= _FEWEST) & new_x & new_y & (self.usual > 0)
        return np.where(usable, share, np.nan)

    def missed(
        self, x: np.ndarray, known: np.ndarray, ahead: int
    ) -> np.ndarray:
        """Returns the share of moved targets that a copy with blanks misses.

        Blank days are large errors, so a regression can't see such a copy.
        Targets that repeat an earlier value don't count, since an honest lag
        equals those too. A series is NaN with too few rows, when the misses
        aren't blanks, or when the target repeats itself after a fixed time.
        """
        row, target = self._pairs(known, ahead)
        code, y, moved = self.code[row], self.y[target], self.moved[target]
        other = np.abs(x[row] - y) > 1e-9 * np.abs(y)
        count = self._sum(code, moved)
        share = self._sum(code, other & moved) / np.maximum(count, 1)
        share[(count < _FEWEST) | (self.usual == 0)] = np.nan
        if np.any(share < _SHARE):
            blank = self._blank(x, row[other])
            repeated = self._repeated(target[moved]) >= 0.5
            share[~blank | repeated] = np.nan
        return share

    def _pairs(self, known: np.ndarray, ahead: int) -> tuple:
        """Pairs inputs with targets that came out after they were known."""
        row = np.arange(len(known))
        target = row + ahead
        keep = (target > self._start) & (target < self._end)
        row, target = row[keep], target[keep]
        early = known[row] < self.released[target]
        return row[early], target[early]

    def _blank(self, x: np.ndarray, row: np.ndarray) -> np.ndarray:
        """Marks series where an input is left blank on most of these rows.

        A blank is zero or the value of the row before, where the input
        rarely has those. A plan that is kept on most days misses the target
        now and then too, but with any number. If it has zeros on free days,
        most of those days stay free, so most of its zeros are right.
        """
        code, found = self.code[row], np.zeros(self.count, dtype=bool)
        misses, rows = self._sum(code, None), self._sum(self.code, None)
        same = x == np.append(np.nan, x[:-1])
        for blank, wrong in ((x == 0, _MOST), (same, 0.0)):
            total = self._sum(self.code, blank)
            least = np.maximum(_MOST * misses, wrong * total)
            enough = self._sum(code, blank[row]) >= least
            found |= enough & (total < _RARE * rows)
        return found

    def _repeated(self, target: np.ndarray) -> np.ndarray:
        """Returns how often the best fixed lag repeats the given targets.

        A roster can repeat every two weeks, which is no season of its dates.
        """
        best = np.zeros(self.count)
        for lag in range(2, _NEWEST):
            row = target[target - lag >= self._start[target]]
            code = self.code[row]
            count = self._sum(code, None)
            enough = count >= _FEWEST
            if not enough.any():
                break
            same = self._sum(code, self.y[row] == self.y[row - lag])
            best = np.maximum(best, enough * same / np.maximum(count, 1))
        return best

    def _new(self, code, previous, values) -> tuple[np.ndarray, np.ndarray]:
        """Removes a linear effect, flagging series where something is left."""
        rest = values - self._fit(code, previous, values)
        total = self._sum(code, values**2)
        return rest, self._sum(code, rest**2) > 1e-12 * total

    def _fit(self, code, x, y) -> np.ndarray:
        """Regresses y on x in each series. Both have a mean of zero."""
        slope = self._sum(code, x * y) / self._sum(code, x**2)
        return np.nan_to_num(slope)[code] * x


def _honest(panel: _Panel, x, known, ahead: int, close: np.ndarray) -> list:
    """Lists the matching series whose earlier targets say as much as x."""
    found = []
    for code in np.flatnonzero(close):
        rows = np.flatnonzero(panel.code == code)
        series = _leak_formulas.Series(panel.y[rows], panel.released[rows], 1)
        if not _leak_formulas.surprising(
            series, x[rows], known[rows], ahead, _SHARE
        ):
            found.append(code)
    return found


def _worst(panel: _Panel, name: str, x, known: np.ndarray, reach: int) -> dict:
    """Finds the date offset at which an input matches the most series."""
    detailed = panel.detailed(x)
    found = {}
    for score in (panel.unexplained, panel.missed):
        # Prefer the same date, then the nearest one, when several match.
        for ahead in sorted(range(-reach, reach + 1), key=abs):
            share = score(x, known, ahead)
            match = detailed & (share < _SHARE)
            most = found.get("series", 0)
            if match.sum() > most and score == panel.unexplained:
                match[_honest(panel, x, known, ahead, match)] = False
            close = share[match]
            if len(close) > most:
                found = {
                    "input": name,
                    "match": "repeats",
                    "periods_ahead": ahead,
                    "series": len(close),
                    "checked": int(np.isfinite(share).sum()),
                    "unexplained": float(np.median(close)),
                }
    return found


def _own(panel: _Panel, functions: abc.Iterable[tuple], horizon: int):
    """Yields the values of the user's date functions, as a model sees them.

    A function can look up a table that holds later answers. Its value counts
    as known when the longest forecast of that date starts.
    """
    dates = panel.rows["ds"].dt.tz_localize("UTC")
    known = panel.issued(horizon)
    for name, function, zone in functions:
        # Training calls the same function and reports its errors.
        with contextlib.suppress(Exception):
            local = dates.dt.tz_convert(zone)
            values = {date: float(function(date)) for date in local.unique()}
            x = local.map(values).to_numpy()
            if np.isfinite(x).all():
                yield name, x, known


def _declared(panel: _Panel, config):
    """Yields the values of each input column and when they were known."""
    for name in (*config.known, *config.past):
        known = panel.released
        if name in config.known:
            known = panel.rows["known_at"].to_numpy()
        yield name, panel.rows[name].to_numpy(dtype=float), known


def date_functions(models) -> list[tuple]:
    """Lists the distinct date functions of named models."""
    found = {}
    if isinstance(models, abc.Mapping):
        for recipe in models.values():
            for name, function, zone in encoders.own_functions(recipe):
                found[name, id(function), zone] = name, function, zone
    return list(found.values())


def scan(
    config, history: pd.DataFrame, models=None, *, untested: bool = False
) -> pd.DataFrame:
    """Compares every numeric input with targets it could not have known.

    Known inputs count as known at known_at, and past inputs when their row's
    target was released. Date functions of named models are checked as well.
    With untested=True the table also has a row for each input with too few
    rows to look for averages and totals.
    """
    functions = date_functions(models)
    if not (config.known or config.past or functions):
        return pd.DataFrame(columns=COLUMNS)
    season = presets.season(config.freq)
    panel = _Panel(history, {season, 7 * season} if season > 1 else ())
    found = [
        _worst(panel, *values, config.horizon)
        or _leak_formulas.search(values[0], panel, *values[1:], season)
        for values in (
            *_declared(panel, config),
            *_own(panel, functions, config.horizon),
        )
    ]
    table = pd.DataFrame([row for row in found if row], columns=COLUMNS)
    if untested:
        return table
    tested = table["match"] != _leak_formulas.UNTESTED
    return table[tested].reset_index(drop=True)


def _sentence(row) -> str:
    """Explains one finding and what to do about it."""
    when = "on the same date"
    if row.periods_ahead:
        side = "later" if row.periods_ahead > 0 else "earlier"
        periods = abs(row.periods_ahead)
        plural = "s" if periods > 1 else ""
        when = f"{periods} period{plural} {side}"
    verb = "almost repeats the target"
    if row.match == "combines":
        verb = "can be computed from several targets, up to the one"
    return (
        f"{row.input!r} {verb} {when} in {row.series} of {row.checked} "
        "series checked, before that target was released"
    )


def check(config, history: pd.DataFrame, models=None) -> None:
    """Warns about inputs that would make past accuracy look too good."""
    found = scan(config, history, models)
    if found.empty:
        return
    details = ". ".join(map(_sentence, found.itertuples()))
    warnings.warn(
        f"{details}. Remove it, or correct the time when it became known. "
        "Accuracy on past dates may not hold for new forecasts.",
        LeakageWarning,
        stacklevel=_callers.depth(),
    )
