# SPDX-License-Identifier: SUL-1.0
"""Plan automatic validation windows from released model inputs."""

import dataclasses

import pandas as pd

from falak_ml.forecast import _local_minimum
from falak_ml.forecast import _local_recipes
from falak_ml.forecast import _origins
from falak_ml.forecast import _pooled
from falak_ml.forecast import _predictor_plan as plan
from falak_ml.forecast import _predictor_presets
from falak_ml.forecast import _ragged
from falak_ml.forecast import _staggered_training
from falak_ml.forecast.local_fallback import _Fallback
from falak_ml.forecast.neural import _Neural
from falak_ml.forecast.panel import _calendar
from falak_ml.forecast.regression import _Regression


def requirement(model, series, known):
    """Returns a structural minimum per ID before any pooled fit."""
    if isinstance(model, _Regression):
        return _local_minimum.Requirement(model.spec.width)
    if isinstance(model, _Neural):
        return _local_minimum.Requirement(_local_minimum.neural(model))
    if not _local_recipes.is_local(model):
        return _local_minimum.Requirement(1)
    spec = _local_recipes.encode(model)
    return _local_minimum.resolve(
        spec["name"], model, spec["parameters"], series=series, known=known
    ) or _local_minimum.Requirement(1)


def eligible_count(part, config, width, gap, lead):
    """Counts released targets with positive weight without building X."""
    rows = len(part) - width - lead + 1
    if rows <= 0:
        return 0
    known = dict(config.known_by_horizon).get(lead - gap, config.known)
    dates = part["ds"].to_numpy()
    cutoffs = None
    if gap:
        cutoffs = _calendar(dates[0], len(part) + gap, config.freq)[gap:]
        cutoffs = cutoffs.to_numpy()
    # Training.eligible uses the number of origins, dates and releases only.
    # Zero-column views avoid materializing the lag and covariate matrices.
    values = part["y"].to_numpy()[None, :]
    empty = values[:, :, None][:, :, :0]
    training = _pooled.Training(
        targets=values,
        origins=empty[:, width - 1 :],
        known=empty,
        dates=dates,
        cutoffs=cutoffs,
        known_at=part["known_at"].to_numpy()[None, :] if known else None,
        releases=part["released_at"].to_numpy()[None, :],
    )
    count, keep = training.eligible(lead)
    if not count or not config.sample_weight:
        return count
    weights = part[config.sample_weight].to_numpy()[-rows:]
    return int(((weights if keep is None else weights[keep[0]]) > 0).sum())


def leads(strategy, horizon, bridges):
    """Returns the actual lead offsets required by a training pool."""
    if strategy == "recursive":
        return (1,)
    return sorted(
        {
            int(bridge) + offset
            for bridge in bridges.unique()
            for offset in range(1, horizon + 1)
        }
    )


def _shortfall(name, model, parts, config, bridges):
    """Checks each actual fit, including a nested rolling search."""
    need = requirement(model, len(parts), len(config.known))
    for part in parts:
        key = part["unique_id"].iat[0]
        width = need.rows(config.horizon, int(bridges.loc[key]))
        if len(part) < width:
            return (
                f"{name!r} needs at least {width} released rows per series"
                f" but {key!r} has {len(part)}"
            )
        if not _local_recipes.covers_changepoints(model, part["ds"]):
            return (
                f"{name!r} needs training dates covering changepoints"
                f" for {key!r}"
            )
        first = need.unavailable(part, config.horizon, bool(config.known))
        if first is not None:
            return (
                f"{name!r} has unavailable inner inputs for {key!r} at {first}"
            )
    return None


def covers(config, candidates, part, bridge) -> bool:
    """Whether every candidate can forecast one series from its releases."""
    bridges = pd.Series({part["unique_id"].iat[0]: bridge})
    for name, candidate in candidates.items():
        model = candidate
        if isinstance(candidate, _Fallback):
            if len(part) < candidate.min_history:
                continue
            model = candidate.model
        if _shortfall(name, model, (part,), config, bridges):
            return False
    return True


def _problem(config, schema, history, rows, candidates):
    """Returns the first known shortfall, without using performance or y."""
    sizes = history.groupby("unique_id").size()
    bridges = rows.set_index("unique_id")["n_train"] - sizes
    parts = tuple(part for _, part in history.groupby("unique_id"))
    pools = list(_staggered_training.pools(history, schema, bridges))
    for name, candidate in candidates.items():
        model = candidate
        active = parts
        if isinstance(candidate, _Fallback):
            active = tuple(
                part for part in parts if len(part) >= candidate.min_history
            )
            model = candidate.model
        problem = _shortfall(name, model, active, config, bridges)
        if problem:
            return problem
        if not isinstance(model, _Regression):
            continue
        width = model.spec.width
        for gap, subset in pools:
            for lead in leads(model.strategy, config.horizon, subset):
                if not any(
                    eligible_count(part, config, width, int(gap), lead)
                    for part in parts
                ):
                    return (
                        f"{name!r} has no eligible training target at lead "
                        f"{lead} with lookback {width} and release gap {gap}"
                    )
    return None


@dataclasses.dataclass(frozen=True)
class Requirements:
    """Supplies the final candidate policy for automatic planning only."""

    models: object
    preset: str | None
    exclude: object
    on_error: str
    # A preview keeps three windows, as fit does for models that you pass.
    preview: bool = False

    def _candidates(self, config, prefix, size, spacing):
        """Retries only a history-dependent absence of preset members."""
        try:
            _, candidates = plan.prepare(
                config,
                prefix,
                self.models,
                size,
                spacing,
                None,
                self.preset,
                0,
                self.exclude,
            )
        except _predictor_presets.NoAvailableModels:
            if self.models is not None or size == 1:
                raise
            # A later first origin can make a previously omitted member
            # such as the seasonal baseline eligible after exclusions.
            return None
        return candidates

    def limit(self, config, prefix, count, spacing):
        """Retains consecutive origins ending at the last validation date."""
        if self.on_error == "skip" and self.models is not None:
            # An infeasible candidate can be dropped by the failure policy.
            return count
        frame, schema = _ragged.checked_history(
            prefix,
            config.freq,
            config.known,
            config.static,
            config.categorical,
            config.past,
            sample_weight=config.sample_weight,
        )
        requests = _origins.schedule(
            frame, config.horizon, count, spacing, None
        )
        folds = list(requests.groupby("origin", sort=True))
        for size in range(count, 0, -1):
            candidates = self._candidates(config, prefix, size, spacing)
            if candidates is None:
                continue
            if self.on_error == "skip":
                return size
            for origin, rows in folds[-size:]:
                history = frame.loc[frame["released_at"] < origin]
                problem = _problem(config, schema, history, rows, candidates)
                if problem:
                    break
            else:
                return size
        raise ValueError(
            f"Insufficient released history for automatic windows at "
            f"{origin}. Candidate {problem}"
        )
