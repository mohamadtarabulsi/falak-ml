# SPDX-License-Identifier: SUL-1.0
"""Estimates what marketing spend added to sales."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.effects import _estimates
from falak_ml.effects import _spend_budget
from falak_ml.effects import _spend_fit
from falak_ml.effects import _spend_reports
from falak_ml.forecast import _column_roles
from falak_ml.forecast import _saved
from falak_ml.forecast import data as sources
from falak_ml.tables import _columns

_FEWEST = 40


class SpendEffect(_saved.Saved):
    """What each channel added to sales, with ranges and a better split."""

    def __init__(self, data, fit, board: pd.DataFrame, used: str):
        """Holds a finished fit. Use spend_effect to make one."""
        self._data = data
        self._fit = fit
        self._board = board
        self._used = used

    def channels(self, level: float = 0.9) -> pd.DataFrame:
        """Lists spend, added sales and return for each channel.

        return counts all sales that a channel brought per unit spent.
        next_return is what one more unit per period would bring. learned
        says how much the sales narrowed down the assumed effect, from 0 for
        not at all to 1.
        """
        return _spend_reports.channels(
            self._data, self._fit, _estimates.check_level(level)
        )

    def by_date(self) -> pd.DataFrame:
        """Splits the sales of each period into channels and the rest."""
        table = pd.DataFrame(self._fit.paths, columns=self._data.channels)
        table.insert(0, "ds", self._data.dates)
        table["without_spend"] = self._data.sales - self._fit.paths.sum(axis=1)
        return table

    def curve(self, channel: str, level: float = 0.9) -> pd.DataFrame:
        """Returns the sales per period to expect at other levels of spend.

        The last rows go beyond half of the highest spend so far. Trust them
        less, as nothing like it has been tried.
        """
        if channel not in self._data.channels:
            raise ValueError(f"Expected channel in {self._data.channels}")
        index = self._data.channels.index(channel)
        spend = np.linspace(0, 1.5 * self._data.spend[:, index].max(), 31)
        steady = np.zeros((len(spend), 1, len(self._data.channels)))
        steady[:, 0, index] = spend
        added = self._fit.adds(steady)[:, :, index].T
        mean, low, high = _spend_reports.quantiles(
            added, _estimates.check_level(level)
        )
        return pd.DataFrame(
            {"spend": spend, "sales": mean, "low": low, "high": high}
        )

    def split(
        self,
        budget: float | None = None,
        *,
        limit: float = 0.5,
        level: float = 0.9,
    ) -> pd.DataFrame:
        """Suggests how to divide spend per period between the channels.

        Args:
            budget: Spend per period to divide. By default, as much as now.
            limit: Largest change of each channel, as a share of its spend
                now. Larger changes leave the range that the data cover.
            level: Share of cases in which the gain should lie in its range.

        Returns:
            One row per channel with spend per period now and suggested, and
            the change in sales. The last row adds everything up. chance
            is the chance that the change in sales is above zero.
        """
        level = _estimates.check_level(level)
        now = self._data.spend.mean(axis=0)
        budget = float(now.sum()) if budget is None else float(budget)
        if budget <= 0 or not 0 < limit <= 1:
            raise ValueError("Expected budget > 0 and limit from 0 to 1")
        best = _spend_budget.divide(self._fit, now, budget, limit)
        change = self._fit.adds(best) - self._fit.adds(now)
        change = np.column_stack([change, change.sum(axis=1)])
        mean, low, high = _spend_reports.quantiles(change, level)
        return pd.DataFrame(
            {
                "channel": [*self._data.channels, "total"],
                "now": [*now, now.sum()],
                "suggested": [*best, best.sum()],
                "sales_change": mean,
                "low": low,
                "high": high,
                "chance": (change > 0).mean(axis=0),
            }
        )

    def leaderboard(self) -> pd.DataFrame:
        """Ranks the models by their error on later periods.

        plain_line is what a simple chart of sales against spend suggests.
        If no_effect comes first, spend doesn't help to predict sales. A low
        error alone doesn't make the returns right.
        """
        return self._board.copy()

    def report(self, level: float = 0.9) -> str:
        """Explains the result in plain sentences."""
        return _spend_reports.explain(
            self._data,
            self._fit,
            self._board,
            self._used,
            _estimates.check_level(level),
        )


def _numbers(frame: pd.DataFrame, names: list[str]) -> np.ndarray:
    """Reads columns that must be complete."""
    table = _columns.convert(frame[names], names).apply(pd.to_numeric)
    gaps = [name for name in names if table[name].isna().any()]
    if gaps:
        raise ValueError(
            f"{gaps[0]!r} has gaps. Fill them, with 0 where nothing was spent."
        )
    return table.to_numpy(dtype=float).reshape(len(table), len(names))


def _calendar(frame: pd.DataFrame, time: str) -> tuple[pd.Series, float]:
    """Reads the dates and the length of a period in days."""
    dates = pd.to_datetime(frame[time]).dt.as_unit("ns")
    if dates.dt.tz is not None:
        dates = dates.dt.tz_localize(None)
    steps = dates.sort_values().diff().dropna() / pd.Timedelta(1, "D")
    if steps.min() <= 0:
        raise ValueError(
            "Expected one row per period. Add up rows with the same date."
        )
    if steps.max() > 1.2 * steps.min():
        raise ValueError("Some periods are missing. Add a row for each one.")
    return dates, float(steps.median())


def _check_known(known, channels) -> dict[str, tuple[float, float]]:
    """Accepts returns measured by experiments."""
    found = {}
    for name, bounds in (known or {}).items():
        if name not in channels:
            raise ValueError(f"known names {name!r}, which isn't in spend")
        if len(bounds) != 2 or not 0 <= bounds[0] < bounds[1]:
            raise ValueError(
                f"Give {name!r} the lowest and the highest return per unit "
                "spent, such as (1.0, 2.5)"
            )
        found[name] = (float(bounds[0]), float(bounds[1]))
    return found


def _time(frame: pd.DataFrame, sales: str) -> str:
    """Finds the column with the dates."""
    if "ds" in frame:
        return "ds"
    found = _column_roles.find(frame, target=sales, series=[]).date
    if not isinstance(found, str):
        raise ValueError(f"Join {found} into one column with the date")
    return found


def _read(data, spend, sales, time, controls, known) -> _spend_fit.Data:
    """Checks the table and puts it in order of time."""
    frame = sources.read_data(data)
    time = time or _time(frame, sales)
    names = [time, sales, *spend, *controls]
    missing = [name for name in names if name not in frame]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if not spend or len(set(names)) < len(names):
        raise ValueError("Name each spend column once, apart from the others")
    if len(frame) < _FEWEST:
        raise ValueError(
            f"Found {len(frame)} periods. At least {_FEWEST} are needed, and "
            "two years are better."
        )
    dates, days = _calendar(frame, time)
    frame = frame.iloc[np.argsort(dates.to_numpy(), kind="stable")]
    money = _numbers(frame, list(spend))
    if (money < 0).any() or (money.max(axis=0) == 0).any():
        raise ValueError("Expected spend of 0 or more, and above 0 at times")
    return _spend_fit.Data(
        pd.DatetimeIndex(dates.sort_values()),
        days,
        tuple(map(str, spend)),
        money,
        _numbers(frame, [sales])[:, 0],
        _numbers(frame, list(controls)),
        _check_known(known, spend),
    )


def spend_effect(
    data: sources.DataSource,
    spend: abc.Sequence[str],
    sales: str,
    *,
    time: str | None = None,
    controls: abc.Sequence[str] = (),
    known: abc.Mapping[str, tuple[float, float]] | None = None,
    models: abc.Sequence[str] | None = None,
) -> SpendEffect:
    """Splits sales into what spend brought and what came anyway.

    Sales are explained by a trend, yearly and weekly cycles, your controls
    and an effect of each channel that arrives with a delay and levels off
    as spend grows. Without an experiment the answer stays uncertain, and
    the ranges say how much.

    Args:
        data: Table or file with one row per day or week.
        spend: Columns with the spend of each channel.
        sales: Column with sales.
        time: Column with the date. By default ds, or the one with dates.
        controls: Other columns that move sales, such as price or holidays.
        known: Return per unit spent as measured by an experiment, as the
            lowest and highest likely value, such as {"tv": (0.8, 1.6)}.
        models: Names from effects.models() to compare. The best on later
            periods is used for the answer. By default all are compared and
            curves is used, because the others can't level off.
    """
    chosen = list(_spend_fit.MODELS if models is None else models)
    unknown = set(chosen).difference(_spend_fit.MODELS)
    if unknown or not set(chosen) - {"no_effect"}:
        raise ValueError(
            f"Expected models from {tuple(_spend_fit.MODELS)}, and at least "
            "one besides no_effect"
        )
    table = _read(data, spend, sales, time, controls, known)
    compared = list(dict.fromkeys(["no_effect", *chosen]))
    board = _spend_fit.later(table, compared)
    used = next(name for name in board["model"] if name != "no_effect")
    if models is None:
        used = "curves"
    return SpendEffect(table, _spend_fit.fit(table, used), board, used)
