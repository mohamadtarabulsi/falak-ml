# SPDX-License-Identifier: SUL-1.0
"""Rebuild a forecast with only some of its ingredients replaced."""

import dataclasses
import functools
import itertools

import numpy as np
import pandas as pd

from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _processors
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import _trial_settings
from falak_ml.forecast.panel import _calendar

DATA, CORRECTIONS, PLAN, MODELS = "new data", "corrections", "inputs", "models"
REASONS = (DATA, CORRECTIONS, PLAN, MODELS)
_KEYS = ["unique_id", "ds"]
_TICK = pd.Timedelta(1, "ns")


@dataclasses.dataclass(frozen=True)
class Side:
    """One of the two forecasts, with everything it was made from.

    Attributes:
        config: Settings of the predictor.
        fit: Its fitted state.
        plan: Inputs for future dates, by series and date, or None.
        forecast: What it predicted, by series and date.
    """

    config: fitting.Config
    fit: fitting.Fit
    plan: pd.DataFrame | None
    forecast: pd.Series

    @property
    def origin(self) -> pd.Timestamp:
        """Returns the first forecast date."""
        return self.fit.first.origin

    @property
    def history(self) -> pd.DataFrame:
        """Returns the training rows by series and date."""
        return self.fit.history.set_index(_KEYS)

    @functools.cached_property
    def setup(self) -> object:
        """Describes the models, their shares and the settings."""
        fit = self.fit
        used = {name: fit.recipes[name] for name in fit.counts}
        total = sum(fit.counts.values())
        shares = {name: votes / total for name, votes in fit.counts.items()}
        roles = self.config.features()
        roles["max_gap"] = self.config.max_gap
        return _trial_settings.describe([used, shares, roles])


def _differ(old: pd.DataFrame, new: pd.DataFrame) -> pd.Series:
    """Marks the shared rows and columns whose values are not the same."""
    keys = old.index.intersection(new.index)
    names = old.columns.intersection(new.columns)
    left, right = old.loc[keys, names], new.loc[keys, names]
    return ~(left.eq(right) | left.isna() & right.isna())


class Worlds:
    """Both forecasts, and every mixture of what went into them."""

    def __init__(self, old: Side, new: Side):
        self.old, self.new = old, new
        self._fits: dict[frozenset[str], fitting.Fit] = {}
        self._forecasts: dict[frozenset[str], np.ndarray] = {}

    @functools.cached_property
    def grid(self) -> pd.MultiIndex:
        """Returns the series and dates that both sides trained and forecast."""
        shared = self.old.forecast.index.intersection(self.new.forecast.index)
        for side in (self.old, self.new):
            trained = side.fit.history["unique_id"].unique()
            shared = shared[shared.get_level_values(0).isin(trained)]
        return shared.sort_values()

    @property
    def last(self) -> pd.Timestamp:
        """Returns the last date that both forecasts cover."""
        return self.grid.get_level_values("ds").max()

    @functools.cached_property
    def corrected(self) -> pd.DataFrame:
        """Marks the past values that were edited between the forecasts."""
        names = ["y", *self.old.config.known, *self.old.config.past]
        old = self.old.history[names]
        new = self.new.history
        return _differ(old, new[new.columns.intersection(names)])

    @functools.cached_property
    def moved_rows(self) -> pd.MultiIndex:
        """Lists rows before the old forecast that only one side has."""
        before = self.new.history.index
        before = before[before.get_level_values("ds") < self.old.origin]
        return self.old.history.index.symmetric_difference(before)

    @functools.cached_property
    def replanned(self) -> pd.DataFrame:
        """Marks inputs on forecast dates that are no longer as planned."""
        if self.old.plan is None or self.new.plan is None:
            return pd.DataFrame(index=self.grid[:0])
        names = [
            name for name in self.old.config.known if name in self.new.plan
        ]
        known = self._plan(True)
        dates = known.index.get_level_values("ds")
        return _differ(self.old.plan[names], known.loc[dates <= self.last])

    @functools.cached_property
    def active(self) -> tuple[str, ...]:
        """Names what is not the same for both forecasts."""
        found = {
            DATA: self.new.origin > self.old.origin,
            CORRECTIONS: len(self.moved_rows) > 0
            or self.corrected.to_numpy().any(),
            PLAN: self.replanned.to_numpy().any(),
            MODELS: self.old.setup != self.new.setup,
        }
        return tuple(name for name in REASONS if found[name])

    def _plan(self, new: bool) -> pd.DataFrame | None:
        """Completes one plan with recorded inputs and the other plan."""
        if self.old.plan is None and self.new.plan is None:
            return None
        history = self.new.history
        dates = history.index.get_level_values("ds")
        recorded = history[dates >= self.old.origin]
        parts = [self.new.plan, recorded]
        parts = [*parts, self.old.plan] if new else [self.old.plan, *parts]
        parts = [part for part in parts if part is not None]
        result = parts[0]
        for part in parts[1:]:
            result = result.combine_first(part)
        return result

    def _history(self, changed: frozenset[str], origin) -> pd.DataFrame:
        """Joins the past of one side with the new rows, if they arrived."""
        past, other = self.old.history, self.new.history
        if CORRECTIONS in changed:
            past, other = other, past
        dates = past.index.get_level_values("ds")
        past = past[dates < self.old.origin]
        parts = [past.reindex(columns=past.columns.union(other.columns))]
        if DATA in changed:
            news = self.new.history
            dates = news.index.get_level_values("ds")
            news = news[dates >= self.old.origin]
            ids = past.index.unique(0).intersection(news.index.unique(0))
            parts = [part.loc[list(ids)] for part in (parts[0], news)]
        rows = pd.concat(parts).sort_index()
        # A column that only one side recorded belongs to the settings.
        rows = rows.fillna(other.reindex(rows.index))
        if _short_gaps.FILLED in rows:
            rows[_short_gaps.FILLED] = rows[_short_gaps.FILLED].eq(True)
        for name in ("available_at", "known_at"):
            if name in rows:
                # Ask what would have been predicted had this been known.
                rows[name] = rows[name].clip(upper=origin - _TICK)
        return rows

    def _refit(self, changed: frozenset[str], origin) -> fitting.Fit:
        """Trains the deployed models of one side on a mixed history."""
        side = self.new if MODELS in changed else self.old
        rows = self._history(changed, origin)
        config, fit = side.config, side.fit
        fixed = [*config.static, *config.categorical]
        if fixed:
            first = rows[fixed].groupby(level=0).transform("first")
            rows = rows.assign(**first)
        history = rows[fit.history.columns.drop(_KEYS)].reset_index()
        reach = max(self.old.config.horizon, self.new.config.horizon)
        leads = _calendar(origin, reach, config.freq).get_loc(self.last) + 1
        config = dataclasses.replace(config, horizon=max(config.horizon, leads))
        recipes = {name: fit.recipes[name] for name in fit.counts}
        ended = (self.new if DATA in changed else self.old).fit.ended
        with _processors.every():
            members = config.refit(history, recipes, ended=ended)
        return fitting.Fit(
            history, recipes, members, fit.validation, fit.counts, None
        )

    def _fitted(self, changed: frozenset[str]) -> fitting.Fit:
        """Returns the original fits where they apply and trains the rest."""
        if not changed:
            return self.old.fit
        if changed == frozenset(self.active) - {PLAN}:
            return self.new.fit
        if changed not in self._fits:
            origin = self.new.origin if DATA in changed else self.old.origin
            self._fits[changed] = self._refit(changed, origin)
        return self._fits[changed]

    def _inputs(self, fit, changed: frozenset[str]) -> pd.DataFrame | None:
        """Selects the planned inputs that a fit asks for."""
        side = self.new if MODELS in changed else self.old
        names = list(side.config.known)
        if not names:
            return None
        grid = pd.MultiIndex.from_frame(fit.first.make_future_dataframe())
        plan = self._plan(PLAN in changed)[[*names, "known_at"]].reindex(grid)
        inside = grid.get_level_values("ds") <= self.last
        if plan.loc[inside, names].isna().any(axis=None):
            raise ValueError("The plans lack inputs for dates to compare")
        # Later dates are not compared, but the models want them filled in.
        plan[names] = plan.groupby(level=0)[names].ffill()
        plan["known_at"] = fit.first.origin - _TICK
        return plan.reset_index()

    def _predict(self, changed: frozenset[str]) -> pd.Series:
        """Predicts with some of the ingredients from the new side."""
        if not changed:
            return self.old.forecast
        if changed == frozenset(self.active):
            return self.new.forecast
        fit = self._fitted(changed - {PLAN})
        rows = fit.predict(self._inputs(fit, changed), "ensemble")
        return rows.set_index(_KEYS)["prediction"]

    def forecast(self, changed: frozenset[str]) -> np.ndarray:
        """Returns the forecasts of the shared grid for one mixture."""
        if changed not in self._forecasts:
            rows = self._predict(changed).loc[self.grid]
            self._forecasts[changed] = rows.to_numpy()
        return self._forecasts[changed]

    def split(self) -> pd.DataFrame:
        """Divides the change among its reasons.

        Each reason gets the average of what it adds over every order in which
        the ingredients could have been replaced, its Shapley value.
        """
        parts = {name: np.zeros(len(self.grid)) for name in REASONS}
        orders = list(itertools.permutations(self.active))
        for order in orders:
            for count, name in enumerate(order):
                before = self.forecast(frozenset(order[:count]))
                after = self.forecast(frozenset(order[: count + 1]))
                parts[name] += (after - before) / len(orders)
        if not self.active:
            # Only another round of training can move such a forecast.
            both = [
                side.forecast.loc[self.grid] for side in (self.old, self.new)
            ]
            parts[MODELS] = (both[1] - both[0]).to_numpy()
        return pd.DataFrame(parts, index=self.grid)
