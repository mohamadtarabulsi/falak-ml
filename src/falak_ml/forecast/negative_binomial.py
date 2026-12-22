# SPDX-License-Identifier: SUL-1.0
"""Fits conditional negative binomial regressions for overdispersed demand."""

from collections import abc
import functools
import numbers
from typing import Any

import numpy as np

from falak_ml.forecast import _count_forecasts as counts
from falak_ml.forecast import _nb_regression as law
from falak_ml.forecast.regression import regression


def negative_binomial_model(
    *,
    dispersion: float | None = None,
    penalty: float = 0.01,
    **options: Any,
) -> counts.Recipe:
    """Fits direct log-link count regressions with quadratic overdispersion.

    Args:
        dispersion: Coefficient of the squared mean in the NB2 variance,
            between zero and 1e8. None estimates it from Poisson residuals
            on training rows. Values below 1e-10 select the Poisson limit.
        penalty: L2 penalty on standardized slopes, between zero and 1e8.
            The intercept is unpenalized.
        **options: Regression features (lags, windows, ewm, transforms and
            calendar). Targets must be nonnegative integers with scale=False.

    Returns:
        A point model for run(). Each lead has its own pooled fit and
        returns the conditional expected count, which can be fractional.
    """
    dispersion = counts.validate_dispersion(dispersion)
    if dispersion is not None and dispersion < 1e-10:
        dispersion = 0.0
    if (
        isinstance(penalty, (bool, np.timedelta64))
        or not isinstance(penalty, numbers.Real)
        or not 0 <= penalty <= 1e8
    ):
        raise ValueError("Expected penalty in [0, 1e8]")
    if options.pop("scale", False) is not False:
        raise ValueError("Negative binomial regression requires scale=False")
    model = regression(None, strategy="direct", scale=False, **options)
    train = functools.partial(
        law.fit, dispersion=dispersion, penalty=float(penalty)
    )
    return counts.Recipe(model.spec, model.calendar, train)


def negative_binomial_quantiles(
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    *,
    dispersion: float | None = None,
    penalty: float = 0.01,
    **options: Any,
) -> counts.Recipe:
    """Computes integer quantiles by inverting each lead's conditional CDF.

    Args:
        quantiles: Distinct probabilities strictly between zero and one.
        dispersion: NB2 dispersion as in negative_binomial_model().
        penalty: L2 penalty as in negative_binomial_model().
        **options: Feature options as in negative_binomial_model().

    Returns:
        A direct marginal quantile forecaster for probabilistic().
    """
    model = negative_binomial_model(
        dispersion=dispersion, penalty=penalty, **options
    )
    return model.with_quantiles(quantiles)


def negative_binomial_samples(
    *,
    dispersion: float | None = None,
    penalty: float = 0.01,
    samples: int = 256,
    seed: int = 0,
    **options: Any,
) -> counts.Recipe:
    """Simulates integer demand with feedback into lag and rolling features.

    Args:
        dispersion: NB2 dispersion as in negative_binomial_model().
        penalty: L2 penalty as in negative_binomial_model().
        samples: Number of independent paths per series, at least two.
        seed: Nonnegative random seed.
        **options: Feature options as in negative_binomial_model().

    Returns:
        A recursive sample forecaster for probabilistic(). One pooled
        one-step fit generates every lead including any publication gap.
    """
    model = negative_binomial_model(
        dispersion=dispersion, penalty=penalty, **options
    )
    return model.with_samples(samples, seed)
