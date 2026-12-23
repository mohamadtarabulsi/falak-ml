# SPDX-License-Identifier: SUL-1.0
"""Recursive predictive simulations for exponential and complex smoothing."""

from collections import abc
import functools

import numpy as np
import pandas as pd

from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._sample_panel import Sampling
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast.smoothing import _ces_fit, _ets_fit, _fixed_fit


def _innovations(
    residuals: list[float],
    relative: bool,
    *,
    method: str,
    rng: np.random.Generator,
    shape: tuple[int, int],
) -> np.ndarray:
    """Generates centered errors in the units of the fitted observation law."""
    if len(residuals) < 2:
        raise ValueError("Need at least two innovations after initialization.")
    errors = np.asarray(residuals)
    if method == "bootstrap":
        if relative:
            # Rescale factors to unit mean while retaining positive support.
            factors = 1 + errors
            errors = factors / factors.mean() - 1
        else:
            errors = errors - errors.mean()
        return rng.choice(errors, size=shape)
    variance = np.mean(np.square(errors))
    if relative:
        # E[1 + e] = 1 and Var[e] equals the fitted relative second moment.
        log_variance = np.log1p(variance)
        return (
            rng.lognormal(-log_variance / 2, np.sqrt(log_variance), shape) - 1
        )
    return rng.normal(0, np.sqrt(variance), shape)


def _model(fit, method, num_samples, quantiles, seed):
    """Prepares reproducible independent streams for each local model."""
    if not isinstance(method, str) or method not in ("bootstrap", "parametric"):
        raise ValueError("method must be bootstrap or parametric.")
    sampling = Sampling.create(num_samples, quantiles, seed)

    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Advances the fitted states across both reporting gap and horizon."""
        panel = features.target_panel(history, future, freq)
        paths = []
        for index, series in enumerate(panel.targets):
            draw = functools.partial(
                _innovations,
                method=method,
                rng=np.random.default_rng([sampling.seed, index]),
                shape=(panel.horizon, sampling.count),
            )
            paths.append(fit(series, panel.horizon, draw=draw))
        return sampling.format(panel, np.stack(paths))

    return predict


def ets_samples(
    code: str = "AAN",
    *,
    period: int = 1,
    damped: bool = False,
    legacy: bool = False,
    num_samples: int = 500,
    quantiles: abc.Sequence[float] | None = None,
    seed: int = 0,
    method: str = "bootstrap",
) -> Forecaster:
    """Simulates conditional paths from the same fitted state as ets.

    Args:
        code: Error, trend and seasonal forms as in ets.
        period: Seasonal cycle length.
        damped: Whether to estimate a damping factor for the trend.
        legacy: Whether to estimate as version 0.7.0 did, see ets.
        num_samples: Positive number of recursive paths per series.
        quantiles: Marginal probabilities to report instead of individual paths.
        seed: Nonnegative integer for reproducible innovations.
        method: Bootstrap centered fitted innovations or use parametric Gaussian
            additive errors and unit-mean lognormal multiplicative factors.

    Returns:
        A distribution forecaster for probabilistic. Each sample ID follows
        one state trajectory through all leads of a series. A path of a
        multiplicative model stops at one percent of the lowest observation
        rather than reach zero.

    Raises:
        ValueError: Invalid settings. At prediction time at least two errors
            after initialization are required.
    """
    return _model(
        _fixed_fit(code, period, damped, legacy),
        method,
        num_samples,
        quantiles,
        seed,
    )


def auto_ets_samples(
    *,
    period: int = 1,
    forms: str = "common",
    max_history: int | None = None,
    legacy: bool = False,
    num_samples: int = 500,
    quantiles: abc.Sequence[float] | None = None,
    seed: int = 0,
    method: str = "bootstrap",
) -> Forecaster:
    """Selects one ETS structure per series then simulates as in ets_samples.

    The comparison uses the same training data, penalty and forms as auto_ets,
    and max_history limits the periods in the same way.
    Sampling conditions on the selected structure and fitted gains.
    """
    return _model(
        _ets_fit(period, forms, max_history, legacy),
        method,
        num_samples,
        quantiles,
        seed,
    )


def auto_ces_samples(
    *,
    period: int = 1,
    legacy: bool = False,
    num_samples: int = 500,
    quantiles: abc.Sequence[float] | None = None,
    seed: int = 0,
    method: str = "bootstrap",
) -> Forecaster:
    """Simulates paths through the complex states selected by auto_ces.

    Settings follow ets_samples. Innovations are always additive. Each path
    updates the latent potential along with the level and seasonal states.
    """
    return _model(
        _ces_fit(period, legacy), method, num_samples, quantiles, seed
    )
