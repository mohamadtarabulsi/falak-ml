# SPDX-License-Identifier: SUL-1.0
"""Bound managed regression searches by released examples at each origin."""

import dataclasses

import numpy as np

from falak_ml.forecast import _origins
from falak_ml.forecast import _predictor_minimum as minimum
from falak_ml.forecast import _ragged
from falak_ml.forecast import _staggered_training
from falak_ml.forecast import _validation
from falak_ml.forecast._auto_search import BoundedSearch, FamilySearch
from falak_ml.forecast._seasonal_search import SeasonalSearch


def requirements(config, suggest):
    """Leaves arbitrary callbacks and specialized samplers untouched."""
    if not isinstance(suggest, FamilySearch) or isinstance(
        suggest, SeasonalSearch
    ):
        return None
    strategies = tuple(
        strategy
        for strategy in suggest.strategies
        if strategy != "recursive"
        or not (config.past or config.known_by_horizon)
    )
    if not strategies:
        raise ValueError(
            "Recursive search cannot use past or known_by_horizon inputs"
        )
    return Requirements(suggest, strategies)


def _capacity(config, history, sizes, gap):
    """Counts usable rows in the pooled training design at a fixed lag."""
    if (
        not config.known
        and not config.sample_weight
        and not (history["available_at"] >= history["origin"]).any()
    ):
        lengths = sizes.to_numpy()

        def regular(width, leads):
            return np.maximum(lengths - width - max(leads) + 1, 0).sum()

        return regular
    parts = tuple(part for _, part in history.groupby("unique_id"))

    def released(width, leads):
        return min(
            sum(
                minimum.eligible_count(part, config, width, gap, lead)
                for part in parts
            )
            for lead in leads
        )

    return released


@dataclasses.dataclass(frozen=True)
class Requirements:
    """Finds one valid choice set for random and adaptive searches."""

    search: FamilySearch
    strategies: tuple[str, ...]
    preset = None
    models = ()

    def limit(self, config, prefix, count, spacing):
        """Drops early automatic windows only when no recipe would fit."""
        for size in range(count, 0, -1):
            if any(self._bounds(config, prefix, size, spacing, None).values()):
                return size
        raise ValueError("Insufficient released history for automatic search")

    def bind(self, config, prefix, windows, step, cutoffs, *, later):
        """Accounts for changing release gaps at blend and calibration dates."""
        bounds = self._bounds(config, prefix, windows, step, cutoffs)
        for history, count in later:
            if count:
                allowed = self._bounds(config, history, count, None, None)
                bounds = {k: min(v, allowed[k]) for k, v in bounds.items()}
        strategies = tuple(s for s in self.strategies if bounds[s])
        if not strategies:
            raise ValueError(
                "Insufficient released history for automatic search"
            )
        width = min(bounds[s] for s in strategies)
        if (
            width >= max(3, 2 * self.search.season)
            and strategies == self.search.strategies
        ):
            return self.search
        return BoundedSearch(
            self.search.names,
            self.search.suggest,
            self.search.season,
            strategies,
            self.search.differences,
            self.search.sampler,
            width,
        )

    def _bounds(self, config, history, windows, step, cutoffs):
        count = _origins.windows(windows, step, cutoffs)
        horizon = config.horizon
        spacing = (
            horizon if step is None else _validation.positive(step, "step")
        )
        frame, schema = _ragged.checked_history(
            history,
            config.freq,
            config.known,
            config.static,
            config.categorical,
            config.past,
            sample_weight=config.sample_weight,
        )
        requests = _origins.schedule(frame, horizon, count, spacing, cutoffs)
        reserve = 7 if "knn" in self.search.names else 1
        period = self.search.season
        widths = sorted({1, 3, period, 2 * period}, reverse=True)
        bounds = dict.fromkeys(self.strategies, widths[0])
        for origin, rows in requests.groupby("origin", sort=True):
            released = frame.loc[frame["released_at"] < origin]
            sizes = released.groupby("unique_id").size()
            targets = rows.set_index("unique_id")["n_train"]
            if not targets.index.isin(sizes.index).all():
                return dict.fromkeys(bounds, 0)
            lengths = sizes.loc[targets.index]
            bridges = targets - lengths
            for gap, subset in _staggered_training.pools(
                released, schema, bridges
            ):
                capacity = _capacity(config, released, sizes, int(gap))
                for strategy, maximum in bounds.items():
                    leads = minimum.leads(strategy, horizon, subset)
                    limit = min(maximum, int(lengths.min()))
                    bounds[strategy] = next(
                        (
                            w
                            for w in widths
                            if w <= limit and capacity(w, leads) >= reserve
                        ),
                        0,
                    )
        return bounds
