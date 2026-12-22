# SPDX-License-Identifier: SUL-1.0
"""Local forecast attributions from release-aware Shapley refits."""

from collections import abc
import collections
import dataclasses
import math

import numpy as np
import pandas as pd

from falak_ml.forecast import _output
from falak_ml.forecast._types import Forecasters
from falak_ml.forecast import _validation
from falak_ml.forecast import panel
from falak_ml.forecast import shapley_masks
from falak_ml.forecast.data import DataSource

_KEYS = ["model", "unique_id", "origin", "ds", "horizon"]
_AUTO_GROUPS = 6
_MAX_EXACT_GROUPS = 10


@dataclasses.dataclass(frozen=True, eq=False)
class Shapley:
    """Additive forecast breakdown in units of the target.

    Attributes:
        predictions: Per model, origin, series and lead, the masked baseline,
            unmodified prediction, sum of contributions and residual. A
            nonzero residual indicates numerical error in the decomposition.
        contributions: Signed forecast contribution of each input group for
            the same model, origin, series and lead.
        method: Resolved method, either exact or permutation.
        evaluations: Distinct forecasts evaluated per model and origin. Each
            evaluation covers all series and leads in one model call.
    """

    predictions: pd.DataFrame
    contributions: pd.DataFrame
    method: str
    evaluations: int


def _nonnegative(value: int, name: str) -> int:
    """Validates counts and seeds without accepting booleans or durations."""
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.timedelta64))
        or value < 0
    ):
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


@dataclasses.dataclass(frozen=True)
class _Plan:
    """Weighted increments along paths from the baseline to the full input."""

    method: str
    subsets: tuple[int, ...]
    weights: dict[tuple[int, int], float]

    def decompose(
        self, outputs: dict[int, np.ndarray], size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Combines marginal contributions and checks arithmetic range."""
        baseline, prediction = outputs[0], outputs[self.subsets[-1]]
        values = np.zeros((size, len(prediction)))
        try:
            with np.errstate(over="raise", invalid="raise"):
                for (subset, index), weight in self.weights.items():
                    included = outputs[subset | (1 << index)]
                    values[index] += weight * (included - outputs[subset])
                total = values.sum(axis=0)
                residual = prediction - baseline - total
        except FloatingPointError as error:
            raise ValueError("Contributions exceeded numeric range") from error
        return values, total, residual


def _plan(size: int, method: str, permutations: int, seed: int) -> _Plan:
    """Enumerates exact increments or counts transitions in sampled orders."""
    permutations = _validation.positive(permutations, "permutations")
    seed = _nonnegative(seed, "seed")
    if not isinstance(method, str) or method not in (
        "auto",
        "exact",
        "permutation",
    ):
        raise ValueError("method must be auto, exact or permutation")
    if method == "auto":
        method = "exact" if size <= _AUTO_GROUPS else "permutation"
    if method == "exact":
        if size > _MAX_EXACT_GROUPS:
            raise ValueError("Exact attribution supports up to 10 groups")
        subsets = tuple(range(1 << size))
        # For a given group, every predecessor count is equally likely.
        # Conditional on that count, every predecessor set is equally likely.
        weights = {
            (subset, index): 1
            / (size * math.comb(size - 1, subset.bit_count()))
            for subset in subsets
            for index in range(size)
            if not subset & (1 << index)
        }
        return _Plan(method, subsets, weights)

    generator = np.random.default_rng(seed)
    counts = collections.Counter()
    visited = {0}
    for _ in range(permutations):
        subset = 0
        for index in generator.permutation(size).tolist():
            counts[subset, index] += 1
            subset |= 1 << index
            visited.add(subset)
    weights = {key: count / permutations for key, count in counts.items()}
    return _Plan(method, tuple(sorted(visited)), weights)


def _refits(
    prepared: panel.Panel,
    origin: pd.Timestamp,
    horizon: int,
    max_history: int | None,
    models: dict,
    groups: list[shapley_masks.Group],
    plan: _Plan,
) -> abc.Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Evaluates each distinct coalition once per forecaster at this origin."""
    history, future = prepared.window(
        origin, horizon, max_history=max_history, include_releases=True
    )
    future.attrs["forecast_origin"] = origin
    mask = shapley_masks.prepare(groups, history)
    grid = future[["unique_id", "ds"]].copy()
    scored = _output.annotate(grid, history, origin, horizon)
    for name, model in models.items():
        outputs = {}
        for subset in plan.subsets:
            train, inputs = mask.apply(history, future, subset)
            try:
                result = model(train, inputs, freq=prepared.freq)
                outputs[subset] = _output.aligned(grid, result)[scored.index]
            except Exception as error:
                included = [
                    group.name
                    for i, group in enumerate(groups)
                    if subset & (1 << i)
                ]
                error.add_note(
                    f"Model {name!r} at {origin} with {included!r} restored"
                )
                raise
        values, total, residual = plan.decompose(outputs, len(groups))
        predictions = scored.assign(
            model=name,
            baseline=outputs[0],
            prediction=outputs[plan.subsets[-1]],
            attribution_sum=total,
            residual=residual,
        )
        contributions = pd.concat(
            [
                predictions[_KEYS].assign(group=group.name, contribution=row)
                for group, row in zip(groups, values, strict=True)
            ],
            ignore_index=True,
        )
        yield predictions, contributions


def shapley(
    data: DataSource,
    models: Forecasters,
    *,
    horizon: int,
    lag_groups: abc.Mapping[str, abc.Sequence[int]] | None = None,
    feature_groups: abc.Mapping[str, abc.Sequence[str]] | None = None,
    future_groups: abc.Mapping[str, abc.Sequence[str]] | None = None,
    windows: int = 0,
    live: bool = True,
    step: int | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    max_history: int | None = None,
    method: str = "auto",
    permutations: int = 32,
    seed: int = 0,
) -> Shapley:
    """Explains individual forecasts using groups of input observations.

    Each model is refit on released data for subsets of groups. The baseline
    replaces every selected input, keeping all other inputs unchanged.
    Contributions allocate the difference between this baseline and the
    original forecast, sharing interactions across groups. Each group spans
    all series. Overlap within a domain is invalid.

    Args:
        data: A regular panel or path accepted by forecast.predict.
        models: Named deterministic forecasters that fit from scratch.
        horizon: Number of forecast periods per origin.
        lag_groups: Names mapped to target lags. Lag 1 is the last released
            training row. A masked value uses the nearest earlier value of
            that series outside every lag group. Without any group mappings,
            explain only lag 1, named latest.
        feature_groups: Names mapped to training covariates to delay one
            period within each series, retaining the first value.
        future_groups: Names mapped to known covariates to hold at their last
            original training value throughout the bridge and horizon.
        windows: Number of historical origins ending at the last full horizon.
        live: Include the next horizon after the observed series.
        step: Distance between historical origins. Defaults to horizon.
        freq: Shared regular pandas frequency.
        known: Numeric covariates published strictly before each origin.
        max_history: Maximum periods retained per series.
        method: Use exact for at most ten groups, permutation to sample
            orderings, or auto for exact up to six and permutation above six.
        permutations: Number of complete random orders for permutation.
        seed: Nonnegative seed for sampling the same orders for all models.

    Returns:
        Per-target predictions, contributions and method details.

    Raises:
        ValueError: For invalid groups, settings, data or prediction grids.
    """
    if not isinstance(live, bool):
        raise ValueError("live must be a boolean")
    windows = _nonnegative(windows, "windows")
    if not windows and not live:
        raise ValueError("Select historical windows or set live=True")
    horizon = _validation.positive(horizon, "horizon")
    prepared = panel.prepare(data, freq=freq, known=known)
    lineup = _output.lineup(models)
    groups = shapley_masks.groups(
        lag_groups, feature_groups, future_groups, prepared.known
    )
    plan = _plan(len(groups), method, permutations, seed)
    origins = _output.schedule(prepared, horizon, windows, step, live)
    forecasts, contributions = zip(
        *(
            pair
            for origin in origins
            for pair in _refits(
                prepared, origin, horizon, max_history, lineup, groups, plan
            )
        )
    )
    return Shapley(
        pd.concat(forecasts, ignore_index=True),
        pd.concat(contributions, ignore_index=True),
        plan.method,
        len(plan.subsets),
    )
