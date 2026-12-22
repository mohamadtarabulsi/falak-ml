# SPDX-License-Identifier: SUL-1.0
"""Fits shared ridge regressions from complete histories on Ray workers."""

from collections import abc
import itertools
from typing import Any

import pandas as pd

from falak_ml.forecast import _pooled_ridge as pooled
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _ridge_frozen as frozen
from falak_ml.forecast import _ridge_preprocessing as prep
from falak_ml.forecast import _ridge_windows as windows_api
from falak_ml.forecast import _validation
from falak_ml.forecast import ray_exec


def _summarize(
    shard: pd.DataFrame, spec: pooled.Recipe, index: int
) -> pooled.Partial | str | None:
    """Contracts one worker-local frame and annotates input failures."""
    if not isinstance(shard, pd.DataFrame):
        return f"Shard {index} must contain a pandas DataFrame"
    if len(shard) == 0:
        return None
    try:
        return pooled.summarize(shard, spec)
    except (TypeError, ValueError) as error:
        return f"Shard {index}: {error}"


def _reduce(parts: list, merge: Any) -> Any:
    """Builds a balanced tree of Ray tasks without fetching intermediates."""
    while len(parts) > 1:
        pairs = zip(parts[::2], parts[1::2])
        carry = parts[-1:] if len(parts) % 2 else []
        parts = [merge.remote(a, b) for a, b in pairs] + carry
    return parts[0]


def _submit(
    shards: abc.Iterable[Any], spec: pooled.Recipe, limit: int
) -> pooled.Partial | str | None:
    """Bounds concurrent shard processing and reduces the batches in order."""
    ray = ray_exec._cluster()  # pylint: disable=protected-access
    if isinstance(shards, (pd.DataFrame, str, bytes, ray.ObjectRef)):
        raise TypeError("Pass an iterable of frames or Ray object references")
    recipe = ray.put(spec)
    summarize = ray.remote(num_cpus=1)(_summarize)
    merge = ray.remote(num_cpus=1)(pooled.merge)
    result = _tree(ray, shards, summarize, merge, limit, recipe)
    return None if result is None else ray.get(result)


def _tree(ray, shards, summarize, merge, limit, *args, capture=None):
    """Reduces bounded batches of shard tasks without loading the result."""
    items = enumerate(shards)
    levels = {}
    while True:
        batch = [
            summarize.remote(frame, *args, index)
            for index, frame in itertools.islice(items, limit)
        ]
        if not batch:
            break
        if capture is not None:
            capture.extend(block for block, _ in batch)
            batch = [summary for _, summary in batch]
        root = _reduce(batch, merge)
        # One aggregate per power of two keeps the inter-batch tree shallow.
        level = 0
        while level in levels:
            root = merge.remote(levels.pop(level), root)
            level += 1
        ray.wait([root], fetch_local=False)
        levels[level] = root
    if not levels:
        return None
    roots = [levels[k] for k in sorted(levels, reverse=True)]
    return _reduce(roots, merge)


def fit_ray_ridge(
    shards: abc.Iterable[Any],
    *,
    as_of: Any,
    horizon: int = 1,
    freq: str = "D",
    alpha: float = 1.0,
    lags: abc.Sequence[int] = (1, 2, 7),
    windows: abc.Sequence[int] = (7,),
    ewm: abc.Sequence[float] = (0.3,),
    lag_features: abc.Mapping[str, Any] | None = None,
    log1p: bool = False,
    differences: int | abc.Sequence[int] = (),
    strategy: str = "recursive",
    calendar: bool = True,
    scale: bool = True,
    known: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    max_pending: int = 32,
) -> pooled.Local:
    """Fits a single global ridge forecasting recipe on Ray Core workers.

    Args:
        shards: Pandas frames or Ray object references to these frames.
            Provide unique_id, ds and y, placing each ID in one shard.
            Supply available_at on every nonempty shard or none.
            Series can have unequal lengths. Each series must fit on one
            worker and have a contiguous history up to the same date.
        as_of: First forecast timestamp. Each history must end one step
            earlier. Optional available_at and known_at must precede as_of.
        horizon: Positive number of forecast steps.
        freq: Pandas frequency shared by all series.
        alpha: Finite positive ridge penalty. The intercept is unpenalized.
        lags: Positive target lags.
        windows: Trailing window lengths for rolling statistics.
        ewm: Exponential smoothing factors.
        lag_features: Optional lag_regression settings for rolling, seasonal,
            expanding, statistics, quantiles, offset and scalar ewm. Replaces
            the default windows and ewm. Keep point lags in lags.
        log1p: Apply log(1 + y) before differencing. Requires y above -1.
        differences: Positive lag or sequence of lags applied before scaling.
            Predictions are restored to the original units.
        strategy: Recursive, direct or stacked, as lowercase strings.
        calendar: Include calendar cycles.
        scale: Standardize y independently within each training history.
        known: Numeric covariates with a known_at column and future values.
        static: Numeric features constant within each series.
        past: Historical numeric features. For multiple steps choose direct
            or stacked when using these features.
        sample_weight: Optional nonnegative target-date weight column.
        max_pending: Upper bound on concurrent shard summaries per batch.

    Returns:
        A portable local regression with one shared estimator per fitted
        lead for direct forecasts, or one for recursive and stacked forecasts.
        The driver receives reduced QR factors and bounded per-series state.

    Raises:
        ValueError: For invalid parameters, unreleased or incomplete inputs,
            insufficient eligible rows or invalid numerical values.
        ImportError: If the Ray extra is unavailable.
        RuntimeError: If the caller has not initialized Ray.
    """
    recipe = pooled.recipe(
        as_of=as_of,
        horizon=horizon,
        freq=freq,
        alpha=alpha,
        lags=lags,
        windows=windows,
        ewm=ewm,
        lag_features=lag_features,
        log1p=log1p,
        differences=differences,
        strategy=strategy,
        calendar=calendar,
        scale=scale,
        known=known,
        static=static,
        past=past,
        sample_weight=sample_weight,
    )
    limit = _validation.positive(max_pending, "max_pending")
    result = _submit(shards, recipe, limit)
    return pooled.finish(result, recipe, "Ray")


def _scan(frame, request, unused_index):
    return windows_api.scan(frame, request, check_ids=True)


def _contract(frame, request, plan, unused_index):
    return windows_api.contract(frame, request, plan)


def predict_ray_ridge(
    shards: abc.Iterable[Any],
    *,
    horizon: int = 1,
    n_windows: int = 0,
    step: int | None = None,
    max_history: int | None = None,
    per_series: bool = False,
    fitted: pooled.Local | None = None,
    max_pending: int = 32,
    before_predict: hooks.Before | None = None,
    after_predict: hooks.After | None = None,
    **ridge_options: Any,
) -> list[Any]:
    """Fits shared ridge forecasts and keeps predictions on Ray workers.

    Args:
        shards: Frames or Ray references as for fit_ray_ridge. Histories
            can start on different dates and end together by default. Append
            future known values with null y.
        horizon: Scored periods from each origin, excluding publication delays.
        n_windows: Zero for live prediction or a positive number of historical
            windows. Each origin refits unless fitted is supplied.
        step: Historical origin spacing, defaulting to horizon.
        max_history: Maximum released periods retained per ID in each fold.
        per_series: Allow different observed ends and release delays for
            live forecasts issued on an explicit shared as_of date. With
            fitted and no as_of, anchor live or historical windows to each
            series' own end date.
        fitted: Reuse a fitted Ridge model without refitting. Rebuild lag
            and scale state on the supplied panel. Only as_of can be
            supplied in ridge_options with fitted.
        max_pending: Upper bound on concurrently submitted shard tasks.
        before_predict: Serializable worker callback on model features.
            Preserve the index and columns of each local batch.
        after_predict: Serializable worker callback on predictions in
            original units. Preserve the index. Adjusted values feed back
            into recursive steps, including unscored release gaps.
        **ridge_options: fit_ray_ridge model and input options. Optional as_of
            checks the first date after the common observed prefix.

    Returns:
        One Ray reference to a pandas DataFrame per shard, in input order.
        Historical rows include actual and available_at for retrospective
        scoring. Empty shards produce empty frames.
    """
    callbacks = hooks.Callbacks(before_predict, after_predict)
    spec = frozen.recipe(fitted, horizon, ridge_options)
    request = windows_api.Request(
        spec, n_windows, step, max_history, per_series, reuse=fitted is not None
    )
    return dispatch(shards, fitted, request, callbacks, max_pending)


def dispatch(
    shards: abc.Iterable[Any],
    fitted: pooled.Local | None,
    request: windows_api.Request,
    callbacks: hooks.Callbacks,
    max_pending: int,
) -> list[Any]:
    """Schedules checked requests and retains predictions on workers."""
    limit = _validation.positive(max_pending, "max_pending")
    ray = ray_exec._cluster()  # pylint: disable=protected-access
    if isinstance(shards, (pd.DataFrame, str, bytes, ray.ObjectRef)):
        raise TypeError("Pass an iterable of frames or Ray object references")
    refs = [
        item if isinstance(item, ray.ObjectRef) else ray.put(item)
        for item in shards
    ]
    if not refs:
        raise ValueError("Expected at least one nonempty history")
    config = ray.put(request)
    task = ray.remote(num_cpus=1)
    scanned = _tree(
        ray, refs, task(_scan), task(windows_api.merge), limit, config
    )
    compact = ray.get(task(windows_api.compact).remote(scanned))
    checked = windows_api.checked(compact)
    plan = ray.put(checked)
    if fitted is None:
        reduced = _tree(
            ray,
            refs,
            task(_contract),
            task(windows_api.combine),
            limit,
            config,
            plan,
        )
        models = ray.put(windows_api.solve(ray.get(reduced), request))
    else:
        models = ray.put(frozen.models(fitted, request, checked))
    hooks_ref = ray.put(callbacks)
    predict = task(windows_api.predict)
    results = []
    for start in range(0, len(refs), limit):
        batch = [
            predict.remote(item, config, plan, models, hooks_ref)
            for item in refs[start : start + limit]
        ]
        ray.wait(batch, num_returns=len(batch), fetch_local=False)
        results.extend(batch)
    return results


def _prepare(shard, spec, index):
    """Keeps designs on their workers while the tree reduces summaries."""
    if not isinstance(shard, pd.DataFrame):
        return None, f"Shard {index} must contain a pandas DataFrame"
    if len(shard) == 0:
        return None, None
    try:
        return prep.prepare(shard, spec)
    except (TypeError, ValueError) as error:
        return None, f"Shard {index}: {error}"


class PreparedRayRidge(prep.PreparedRidge):
    """Reusable pooled factors and worker feature blocks on Ray."""

    def to_shards(self) -> list[Any]:
        """Returns one Ray reference to a pandas design per input shard."""
        self._require_open()
        ray = ray_exec._cluster()  # pylint: disable=protected-access
        inspect = ray.remote(num_cpus=1)(prep.inspect)
        return [inspect.remote(block, self._columns) for block in self._blocks]


def preprocess_ray_ridge(
    shards: abc.Iterable[Any],
    *,
    as_of: Any,
    max_pending: int = 32,
    **kwargs: Any,
) -> PreparedRayRidge:
    """Prepares distributed ridge features and reusable QR factors on Ray.

    Args:
        shards: Iterable of frames or Ray references as in fit_ray_ridge.
            Each series must appear in one shard only.
        as_of: First forecast timestamp.
        max_pending: Maximum simultaneous shard summaries per batch.
        **kwargs: Remaining fit_ray_ridge arguments, including horizon,
            strategy, scale, covariates, alpha and sample_weight.

    Returns:
        A context manager with to_shards() for inspection and fit() for
        repeated local solves. Close it to release worker references.
    """
    spec = pooled.recipe(as_of=as_of, **kwargs)
    limit = _validation.positive(max_pending, "max_pending")
    ray = ray_exec._cluster()  # pylint: disable=protected-access
    if isinstance(shards, (pd.DataFrame, str, bytes, ray.ObjectRef)):
        raise TypeError("Pass an iterable of frames or Ray object references")
    blocks = []
    prepare = ray.remote(num_cpus=1, num_returns=2)(_prepare)
    merge = ray.remote(num_cpus=1)(pooled.merge)
    root = _tree(
        ray, shards, prepare, merge, limit, ray.put(spec), capture=blocks
    )
    summary = prep.checked(None if root is None else ray.get(root), "Ray")
    return PreparedRayRidge(spec, summary, blocks)
