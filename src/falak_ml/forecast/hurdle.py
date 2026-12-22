# SPDX-License-Identifier: SUL-1.0
"""Models conditional sale occurrence and positive sizes on a count panel."""

from collections import abc
import functools
from typing import Any

from sklearn import base
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.forecast import _count_forecasts as counts
from falak_ml.forecast import _hurdle_law as law
from falak_ml.forecast.count_regression import _model


def _recipe(
    occurrence: base.BaseEstimator | None,
    size: base.BaseEstimator | None,
    dispersion: float | None,
    options: dict[str, Any],
) -> counts.Recipe:
    """Validates the two estimators, dispersion and target feature options."""
    if occurrence is None:
        occurrence = pipeline.make_pipeline(
            preprocessing.StandardScaler(),
            linear_model.LogisticRegression(max_iter=300),
        )
    if (
        not isinstance(occurrence, base.BaseEstimator)
        or not base.is_classifier(occurrence)
        or not callable(getattr(occurrence, "predict_proba", None))
    ):
        raise ValueError("Expected a classifier with predict_proba")
    dispersion = counts.validate_dispersion(dispersion)
    model = _model(size, "direct", options)
    train = functools.partial(
        law.fit,
        occurrence=occurrence,
        rate=model.estimator,
        dispersion=dispersion,
    )
    return counts.Recipe(model.spec, model.calendar, train)


def hurdle_model(
    *,
    occurrence: base.BaseEstimator | None = None,
    size: base.BaseEstimator | None = None,
    **options: Any,
) -> counts.Recipe:
    """Forecasts expected demand from separate occurrence and size regressions.

    Args:
        occurrence: Cloneable classifier with predict_proba for a nonzero
            count. Defaults to logistic regression with standardized inputs.
        size: Cloneable regressor for the nonnegative mean count beyond the
            first unit conditional on a sale. Defaults to Poisson regression
            with standardized inputs.
        **options: Regression features (lags, windows, ewm, transforms and
            calendar). Targets must be nonnegative integers with scale=False.

    Returns:
        Direct point forecaster for run(). Each lead has an independent fit.
    """
    return _recipe(occurrence, size, 0.0, options)


def hurdle_quantiles(
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    *,
    occurrence: base.BaseEstimator | None = None,
    size: base.BaseEstimator | None = None,
    dispersion: float | None = None,
    **options: Any,
) -> counts.Recipe:
    """Inverts each lead's fitted count distribution including its zero mass.

    Args:
        quantiles: Distinct probabilities strictly inside (0, 1).
        occurrence: Sale classifier as in hurdle_model().
        size: Conditional excess regressor as in hurdle_model().
        dispersion: Negative binomial dispersion of the excess. None estimates
            it on positive sales by moments. Zero selects Poisson.
        **options: Feature options as in hurdle_model().

    Returns:
        Direct marginal quantile forecaster for probabilistic().
    """
    recipe = _recipe(occurrence, size, dispersion, options)
    return recipe.with_quantiles(quantiles)


def hurdle_samples(
    *,
    occurrence: base.BaseEstimator | None = None,
    size: base.BaseEstimator | None = None,
    dispersion: float | None = None,
    samples: int = 256,
    seed: int = 0,
    **options: Any,
) -> counts.Recipe:
    """Simulates integer demand with feedback into occurrence and size.

    Args:
        occurrence: Sale classifier as in hurdle_model().
        size: Conditional excess regressor as in hurdle_model().
        dispersion: Excess count dispersion as in hurdle_quantiles().
        samples: Number of independent paths per series, at least two.
        seed: Nonnegative random seed. Seed custom estimators separately.
        **options: Feature options as in hurdle_model().

    Returns:
        Recursive sample forecaster for probabilistic(). All steps use
        one model pair trained on eligible one-step transitions.
    """
    recipe = _recipe(occurrence, size, dispersion, options)
    return recipe.with_samples(samples, seed)
