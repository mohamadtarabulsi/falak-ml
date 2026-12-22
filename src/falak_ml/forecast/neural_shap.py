# SPDX-License-Identifier: SUL-1.0
"""Explains frozen neural forecasts using released history windows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from falak_ml.forecast import _neural_panel as pooled
from falak_ml.forecast import _neural_shap as inputs
from falak_ml.forecast import _validation
from falak_ml.forecast._neural_fitted import FittedNeural
from falak_ml.forecast._neural_windows import backend
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.shapley import _plan


def _predict(fitted, grid, horizon):
    """Runs the entire frozen forecast, retaining only the requested leads."""
    # pylint: disable-next=protected-access
    result = backend().predict(fitted.recipe, fitted._network, grid)
    values = result["prediction"].to_numpy(dtype=float)
    return values.reshape(-1, grid.horizon)[:, -horizon:]


def _evaluate(fitted, grid, position, groups, reference, plan, prediction):
    """Integrates over complete windows, reusing each distinct coalition."""
    estimates = {plan.subsets[-1]: prediction}
    subsets = plan.subsets[:-1]
    count = len(reference.targets)
    batch = max(1, 128 // count)
    spread = None
    for start in range(0, len(subsets), batch):
        masks = subsets[start : start + batch]
        values = inputs.masked(grid, position, groups, reference, masks)
        paths = _predict(fitted, values, len(prediction))
        paths = paths.reshape(len(masks), count, len(prediction))
        estimates.update(zip(masks, paths.mean(axis=1)))
        if start == 0:
            spread = paths[0].std(axis=0)

    effects, _, residual = plan.decompose(estimates, len(groups.labels))
    if not np.isfinite(effects).all() or not np.isfinite(residual).all():
        raise ValueError("Nonfinite attribution. Rescale model inputs.")
    return estimates[0], spread, effects, residual


def _rows(fitted, grid, origin, groups, backgrounds, plan, horizon):
    """Returns one contribution per ID, lead and feature role."""
    predictions = _predict(fitted, grid, horizon)
    shift = fitted.recipe.output_chunk_shift
    bridge = grid.horizon - horizon
    for index, prediction in enumerate(predictions):
        start = index * grid.horizon + bridge
        rows = grid.keys.iloc[start : start + horizon].copy()
        reference = backgrounds(rows["unique_id"].iloc[0])
        base, spread, effects, residual = _evaluate(
            fitted, grid, index, groups, reference, plan, prediction
        )
        rows["origin"] = origin
        rows["horizon"] = np.arange(1, horizon + 1, dtype=np.int64) + shift
        rows["bridge"] = bridge
        rows["prediction"] = prediction
        rows["base_value"] = base
        rows["background_std"] = spread
        rows["additivity_error"] = residual
        rows["method"] = plan.method
        rows["n_background"] = len(reference.targets)
        rows["evaluations"] = 1 + (len(plan.subsets) - 1) * len(
            reference.targets
        )
        result = rows.loc[rows.index.repeat(len(groups.labels))].copy()
        result["role"], result["feature"] = zip(*(groups.labels * horizon))
        result["contribution"] = effects.T.ravel()
        yield result


def neural_shap_values(
    fitted: FittedNeural,
    history: DataSource,
    *,
    horizon: int,
    future: DataSource | None = None,
    background: str = "series",
    max_background: int = 8,
    lag_block: int = 1,
    method: str = "auto",
    permutations: int = 32,
    seed: int = 0,
) -> pd.DataFrame:
    """Attributes a neural point forecast to its observed and planned inputs.

    Replaces groups of inputs with the corresponding groups from a released
    historical window. Every coalition starts a new forecast including any
    recursive steps between the last observation and the forecast origin.

    Args:
        fitted: Frozen univariate neural model fitted to one or more IDs.
        history: Observed data accepted by the fitted model's predict method.
        horizon: Number of requested leads.
        future: Known inputs for all future and intermediate dates.
        background: "series" samples windows within each ID and holds static
            inputs fixed. "pooled" samples across IDs and varies static inputs.
        max_background: Maximum reference windows sampled without replacement.
        lag_block: Group this many adjacent target lags, starting at lag one.
        method: "exact", "permutation", or "auto" for exact up to six groups.
        permutations: Number of feature orders for sampled contributions.
        seed: Nonnegative seed for reference sampling and feature orders.

    Returns:
        A table with one row per ID, date and (role, feature) pair. The
        base_value plus all contributions recovers the original prediction.
        Diagnostics include the baseline population standard deviation, the
        number of paths evaluated and the signed additivity error.

    Raises:
        TypeError: If fitted is not a FittedNeural.
        ValueError: If inputs are invalid, unavailable or lack enough history.
    """
    if not isinstance(fitted, FittedNeural):
        raise TypeError("Expected a FittedNeural")
    if not isinstance(background, str) or background not in (
        "series",
        "pooled",
    ):
        raise ValueError("background must be series or pooled")
    vary_static = background == "pooled"
    limit = _validation.positive(max_background, "max_background")
    lag_block = _validation.positive(lag_block, "lag_block")
    horizon = _validation.positive(horizon, "horizon")
    data = read_data(history)
    references = None
    results = []
    for grid, origin in pooled.prediction(fitted, data, horizon, future):
        if references is None:
            references = inputs.History.build(fitted, data)
        groups = inputs.players(fitted.fields, grid, lag_block, vary_static)
        plan = _plan(len(groups.labels), method, permutations, seed)

        steps = grid.known.shape[1] - fitted.recipe.context

        def sample(key, steps=steps, source=references):
            return source.sample(fitted, steps, key, vary_static, limit, seed)

        results.extend(
            _rows(fitted, grid, origin, groups, sample, plan, horizon)
        )
    return pd.concat(results, ignore_index=True).sort_values(
        ["unique_id", "ds"], ignore_index=True
    )
