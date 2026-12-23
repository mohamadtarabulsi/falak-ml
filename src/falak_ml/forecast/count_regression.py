# SPDX-License-Identifier: SUL-1.0
"""Forecasts count rates, Poisson quantiles and autoregressive count paths."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn import base
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.forecast._types import ForecasterBase
from falak_ml.forecast import _distributions
from falak_ml.forecast import _forest_steps
from falak_ml.forecast import _pooled
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _validation
from falak_ml.forecast.regression import _Regression
from falak_ml.forecast.regression import _Window
from falak_ml.forecast.regression import regression


class _Rate(base.RegressorMixin, base.BaseEstimator):
    """Handles the zero boundary and checks the fitted conditional means."""

    def __init__(self, estimator: base.BaseEstimator):
        self.estimator = estimator

    def fit(
        self,
        design: np.ndarray,
        targets: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "_Rate":
        """Fits a fresh regressor unless all labels that count are zero."""
        self.fitted_ = None
        rows = _pooled.Batch(design, targets, [], sample_weight)
        design, targets, weights = rows.weighted()
        if np.any(targets):
            self.fitted_ = _pooled.learn(
                base.clone(self.estimator), design, targets, weights
            )
        return self

    def predict(self, design: np.ndarray) -> np.ndarray:
        """Returns one Poisson rate per input row."""
        if self.fitted_ is None:
            return np.zeros(len(design))
        values = np.asarray(_forest_steps.predict(self.fitted_, design))
        if (
            values.shape != (len(design),)
            or values.dtype.kind not in "iuf"
            or not np.isfinite(values).all()
            or (values < 0).any()
            or (values > 2**52).any()
        ):
            raise ValueError("Expected one rate in [0, 2**52] per example")
        return values.astype(float)


def _sample_paths(
    panel: _Window,
    spec: features.Features,
    samples: int,
    seed: int,
    draw: abc.Callable[[np.ndarray, np.random.Generator], np.ndarray],
) -> np.ndarray:
    """Feeds each draw back through that path's lag and rolling features."""
    size, horizon = panel.inputs.shape[:2]
    rng = np.random.default_rng(seed)
    tail = np.repeat(panel.tail, samples, axis=0)
    last = np.repeat(panel.last, samples, axis=0)
    predictions = np.empty((size, horizon, samples), dtype=np.int64)
    for step in range(horizon):
        design = np.column_stack(
            (last, np.repeat(panel.inputs[:, step], samples, axis=0))
        )
        draws = draw(design, rng)
        predictions[:, step] = draws.reshape(size, samples)
        if step + 1 < horizon:
            tail[:, :-1] = tail[:, 1:]
            tail[:, -1] = draws
            last = spec.advance(tail, last)
    return predictions


def _simulate(
    model: _Regression, panel: _Window, samples: int, seed: int
) -> np.ndarray:
    """Fits one Poisson rate model across all released training blocks."""
    rate = _pooled.batch(panel.groups, (1,)).fit(model.estimator)
    return _sample_paths(
        panel,
        model.spec,
        samples,
        seed,
        lambda design, rng: rng.poisson(rate.predict(design)),
    )


def _validate(history: pd.DataFrame) -> None:
    """Checks count units before any feature or response transformation."""
    if (
        not isinstance(history, pd.DataFrame)
        or not history.columns.is_unique
        or "y" not in history
        or history.y.dtype.kind not in "iuf"
        or history.y.isna().any()
        or (history.y < 0).any()
        or (history.y > 2**52).any()
        or (history.y % 1 != 0).any()
    ):
        raise ValueError("Expected nonnegative integer counts up to 2**52")


@dataclasses.dataclass(frozen=True)
class _Counts(ForecasterBase):
    """Uses the same rates for point and marginal quantile forecasts."""

    model: _Regression
    levels: np.ndarray | None = None
    seed: int | None = None

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Forecasts a pooled count panel on its original scale."""
        _validate(history)
        return self.predict(self.model.prepare(history, future, freq), future)

    def predict(self, panel: _Window, future: pd.DataFrame) -> pd.DataFrame:
        """Evaluates a prepared panel, including predictor-specific inputs."""
        rows = future[["unique_id", "ds"]].copy().reset_index(drop=True)
        label = "quantile"
        if self.seed is None:
            # pylint: disable-next=protected-access
            predictions = self.model._forecast(panel)
            if self.levels is not None:
                predictions = stats.poisson.ppf(
                    self.levels, predictions[:, :, None]
                )
            if not np.isfinite(predictions).all():
                raise ValueError("Poisson quantiles must be finite")
        else:
            predictions = _simulate(
                self.model, panel, len(self.levels), self.seed
            )
            label = "sample"
        if self.levels is not None:
            rows = _distributions.expand(rows, label, self.levels)
        order = np.argsort(panel.keys.index.to_numpy())
        rows["prediction"] = predictions.reshape(len(future), -1)[order].ravel()
        return rows


def _model(
    estimator: base.BaseEstimator | None, strategy: str, options: dict[str, Any]
) -> _Regression:
    """Scales only the design matrix so counts retain their original units."""
    if options.pop("scale", False) is not False:
        raise ValueError("Poisson regression requires scale=False")
    if estimator is None:
        estimator = pipeline.make_pipeline(
            preprocessing.StandardScaler(),
            linear_model.PoissonRegressor(max_iter=300),
        )
    template = regression(estimator, strategy=strategy, scale=False, **options)
    return dataclasses.replace(template, estimator=_Rate(template.estimator))


def poisson_model(
    estimator: base.BaseEstimator | None = None,
    *,
    strategy: str = "direct",
    **options: Any,
) -> _Counts:
    """Fits a pooled conditional mean for nonnegative integer targets.

    Args:
        estimator: Cloneable regressor predicting nonnegative means.
            Defaults to a PoissonRegressor with standardized features.
        strategy: "direct" fits each lead. "stacked" shares one fit with a
            lead feature. "recursive" feeds the one-step rate into later lags.
        **options: Lag, window, ewm, calendar and transform options accepted
            by regression(). Target scaling must remain disabled.

    Returns:
        Point forecaster for run(). Predicted means can be fractional.
    """
    return _Counts(_model(estimator, strategy, options))


def poisson_quantiles(
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    *,
    estimator: base.BaseEstimator | None = None,
    strategy: str = "direct",
    **options: Any,
) -> _Counts:
    """Inverts the Poisson CDF at each lead's fitted conditional mean.

    Args:
        quantiles: Distinct probabilities strictly inside (0, 1).
        estimator: Optional rate regressor as in poisson_model().
        strategy: "direct" or "stacked" for fixed-origin rate estimation.
        **options: Feature options as in poisson_model().

    Returns:
        Marginal quantile forecaster for probabilistic().
    """
    levels = _validation.levels(quantiles)
    if levels is None:
        raise ValueError("Expected quantiles")
    if strategy not in ("direct", "stacked"):
        raise ValueError("Expected direct or stacked strategy")
    return _Counts(_model(estimator, strategy, options), np.sort(levels))


def poisson_samples(
    *,
    estimator: base.BaseEstimator | None = None,
    samples: int = 256,
    seed: int = 0,
    **options: Any,
) -> _Counts:
    """Simulates recursive paths with independent Poisson innovations.

    Args:
        estimator: Optional rate regressor as in poisson_model().
        samples: Number of paths per series, at least two.
        seed: Nonnegative integer for reproducible draws. Seed any
            stochastic estimator separately.
        **options: Feature options as in poisson_model().

    Returns:
        Sample path forecaster for probabilistic().
    """
    count = _validation.positive(samples, "samples")
    if count < 2:
        raise ValueError("Use at least two samples")
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or seed < 0
    ):
        raise ValueError("Expected a nonnegative integer seed")
    model = _model(estimator, "recursive", options)
    return _Counts(model, np.arange(count), int(seed))
