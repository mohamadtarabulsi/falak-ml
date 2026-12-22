# SPDX-License-Identifier: SUL-1.0
"""Train and compare probabilistic forecasts on publication-aware windows."""

from collections import abc
import dataclasses
import functools
from typing import Any

import numpy as np
import pandas as pd
from sklearn import ensemble

from falak_ml.forecast import _distributions
from falak_ml.forecast import _observed
from falak_ml.forecast import _output
from falak_ml.forecast import _recursive_quantiles
from falak_ml.forecast import _local_distributions
from falak_ml.forecast._types import Forecaster, Forecasters
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.fitted import _training_leads
from falak_ml.forecast.masked_tabular import masked_tabular
from falak_ml.forecast.regression import regression

_KEYS = ["unique_id", "ds"]


def probabilistic(
    data: DataSource,
    models: Forecasters,
    *,
    horizon: int | abc.Sequence[int],
    windows: int | None = None,
    step: int | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    max_history: int | None = None,
) -> pd.DataFrame:
    """Forecasts samples or quantiles on historical or future dates.

    Args:
        data: Regular series with a shared end. First dates may differ.
        models: Named callables. Each must return unique_id, ds, prediction
            and one of sample or quantile. Use the same kind for all models.
        horizon: Number of steps or increasing leads to score after any
            publication delay. Models predict through the last selected lead.
        windows: Historical origins to evaluate. Omit for live forecasts.
        step: Distance between origins. Defaults to the last lead.
        freq: Calendar frequency.
        known: Columns available before the start of each forecast.
        past: Numeric observations released alongside each target.
        static: Numeric constants repeated for each series in history.
        categorical: Static string or integer labels per series. Compatible
            models learn categories separately at each training origin.
        max_history: Optional number of published time steps to keep.

    Returns:
        Long rows with model, origin, reference, horizon, prediction and
        sample or quantile. Historical rows also have actual and available_at.
    """
    if models is None:
        raise ValueError("Provide at least one probabilistic model")
    lineup = _output.lineup(models, wrap=False)
    if isinstance(horizon, (bytes, str)):
        raise ValueError("Expected a step count or increasing leads")
    leads = _training_leads(horizon, "direct")
    horizon = leads[-1]
    if windows is None and step is not None:
        raise ValueError("step requires windows")
    count = 0 if windows is None else _validation.positive(windows, "windows")
    data = _observed.prepare(
        data, freq, known, past, static, categorical, allow_unequal_starts=True
    )
    origins = _output.schedule(data, horizon, count, step, windows is None)
    schema = {}
    kind = None
    frames = []
    for origin in origins:
        history, future = data.window(
            origin, horizon, max_history=max_history, include_releases=True
        )
        future.attrs["forecast_origin"] = origin
        grid = future[_KEYS].copy()
        scored = _output.annotate(grid, history, origin, horizon)
        if len(leads) != horizon:
            scored = scored[scored["horizon"].isin(leads)]
        for name, model in lineup.items():
            try:
                result = _local_distributions.predict(
                    model, history.copy(), future.copy(), data.freq
                )
                label, levels = _distributions.labels(result)
                if kind is not None and label != kind:
                    raise ValueError("Cannot mix quantiles and samples")
                kind = label
                if not np.array_equal(schema.setdefault(name, levels), levels):
                    raise ValueError(
                        "Distribution labels changed across origins"
                    )
                matrix = _distributions.align(grid, result, label, levels)
                rows = _distributions.expand(scored, label, levels)
                rows["prediction"] = matrix[scored.index].ravel()
                rows["model"] = name
                frames.append(rows)
            except Exception as error:
                error.add_note(f"Forecaster {name!r} at {origin}")
                raise
    result = pd.concat(frames, ignore_index=True)
    if windows is None:
        return result
    truth = data.frame.rename(columns={"y": "actual"})
    return result.merge(
        truth[[*_KEYS, "actual", "available_at"]], on=_KEYS, validate="m:1"
    )


def _boosted(level: float):
    """Uses pinball loss to fit a conditional quantile."""
    return ensemble.GradientBoostingRegressor(
        loss="quantile", alpha=level, random_state=0
    )


def _binned(level: float):
    """Fits the same quantile on tables with missing lags."""
    return ensemble.HistGradientBoostingRegressor(
        loss="quantile", quantile=level, early_stopping=False, random_state=0
    )


def _builder(
    strategy: str, paths: int | None, seed: int | None
) -> abc.Callable:
    """Finds the point recipe that each quantile level trains."""
    if strategy not in ("direct", "stacked", "masked", "recursive"):
        raise ValueError(
            "strategy must be 'direct', 'stacked', 'masked' or 'recursive'"
        )
    if strategy == "masked" and paths is None:
        options = {} if seed is None else {"seed": seed}
        return functools.partial(masked_tabular, **options)
    if strategy != "recursive" and (paths is not None or seed is not None):
        raise ValueError(
            "Only recursive forecasts use paths. Only recursive and masked "
            "forecasts use seed"
        )
    return functools.partial(regression, strategy=strategy)


def quantile_regression(
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    *,
    estimator_factory: abc.Callable[[float], Any] = _boosted,
    strategy: str = "direct",
    paths: int | None = None,
    seed: int | None = None,
    **options: Any,
) -> Forecaster:
    """Trains regressors under quantile loss for one or many leads.

    Args:
        quantiles: Distinct probabilities in the open unit interval.
        estimator_factory: Maps a probability to a cloneable quantile
            estimator. The default uses gradient-boosted trees.
        strategy: "direct" fits a model per lead and level. "stacked"
            pools leads within each level. "masked" trains each level like
            masked_tabular, with one lead per example. "recursive" simulates
            paths from one-step conditional quantiles, requiring at least two
            levels. Draws interpolate linearly and clip to the outer levels.
        paths: Simulations per series for recursive forecasts. Defaults to
            512. More paths reduce sampling variability.
        seed: Nonnegative integer for recursive sampling, zero by default,
            or for the leads that "masked" draws.
        **options: Feature and scaling options for forecast.regression, or
            the options of masked_tabular with strategy="masked".

    Returns:
        A probabilistic model. Sorting predictions within each row prevents
        crossing quantiles, including for independently fitted estimators.
    """
    levels = _validation.levels(quantiles)
    if levels is None or not callable(estimator_factory):
        raise ValueError("Expected quantiles and an estimator factory")
    levels = np.sort(levels)
    if strategy == "masked" and estimator_factory is _boosted:
        estimator_factory = _binned
    estimators = [estimator_factory(float(q)) for q in levels]
    if any(estimator is None for estimator in estimators):
        raise ValueError("Expected a quantile estimator at every level")
    build = _builder(strategy, paths, seed)
    models = tuple(build(estimator, **options) for estimator in estimators)
    if strategy == "recursive":
        return _recursive_quantiles.Recursive(
            models,
            levels,
            512 if paths is None else paths,
            0 if seed is None else seed,
        )
    return _QuantileRegression(models, levels)


@dataclasses.dataclass(frozen=True, eq=False)
class _QuantileRegression:
    """Fits independent quantile levels."""

    models: tuple
    levels: np.ndarray

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Fits all quantiles on identical, published data."""
        models, levels = self.models, self.levels
        grid = future[_KEYS]
        raw = np.column_stack(
            [
                _output.aligned(grid, model(history, future, freq=freq))
                for model in models
            ]
        )
        rows = _distributions.expand(grid, "quantile", levels)
        rows["prediction"] = np.sort(raw, axis=1).ravel()
        return rows
