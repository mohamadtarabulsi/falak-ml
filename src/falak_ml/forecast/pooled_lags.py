# SPDX-License-Identifier: SUL-1.0
"""Train pooled forecasters with trailing and seasonal lag statistics."""

from collections import abc
import dataclasses
from typing import Any

from falak_ml.forecast import columnar_spec
from falak_ml.forecast import pooled_features
from falak_ml.forecast.regression import _Regression, regression
from falak_ml.forecast.training_budget import TrainingBudget


def lag_regression(
    estimator: Any = None,
    *,
    lags: abc.Sequence[int] = (1, 2, 7),
    rolling: abc.Sequence[int] = (),
    seasonal: abc.Sequence[tuple[int, int]] = (),
    expanding: bool = False,
    ewm: float | None = None,
    statistics: abc.Sequence[str] | None = None,
    quantiles: abc.Sequence[float] | None = None,
    offset: int = 1,
    strategy: str = "recursive",
    calendar: bool = True,
    scale: bool = False,
    scale_inputs: bool | abc.Sequence[str] | None = None,
    training_budget: TrainingBudget | None = None,
) -> _Regression:
    """Build a pooled regression model with the transforms from lag_features.

    Args:
        estimator: Cloneable scikit-learn regressor, defaulting to ridge
            regression on standardized feature columns.
        lags: Positive point lags in periods, independent of offset.
        rolling: Trailing window lengths of at least two periods.
        seasonal: Pairs of season length and number of seasons to include.
        expanding: Include statistics over the available series prefix.
        ewm: Optional exponential weight in (0, 1], seeded with the first y.
        statistics: Distinct mean, std, sum, min or max. Defaults to mean
            and sample std for fixed windows and mean for expanding.
        quantiles: Extra quantile levels for fixed windows. Exact expanding
            quantiles require retaining all observations and are unsupported.
        offset: Number of periods to the newest statistic input. Measured in
            seasons for seasonal windows and periods for all other statistics.
        strategy: Recursive one-step forecasts, direct models per lead or a
            stacked model with a lead feature. Use lowercase strategy names.
        calendar: Add hour, weekday, year and weekend calendar features.
        scale: Standardize y per ID from the full fitting history before
            calculating lags. Disabled by default to preserve original units.
        scale_inputs: Add a copy of each known or past input measured from
            its series' usual level, or name the inputs. By default only
            predictors do this, for models with scale=True.
        training_budget: Most series or rows to learn from, as a
            TrainingBudget. Uses every row by default.

    Returns:
        A model for fit_regression or the aligned forecasting runner. The
        target feature names in estimator order are available as spec.names.

    Raises:
        ValueError: For invalid transforms, estimator or strategy.
        TypeError: For invalid calendar or scale flags.
    """
    spec = columnar_spec.validate(
        lags, rolling, seasonal, expanding, ewm, statistics, quantiles, offset
    )
    if expanding and quantiles is not None:
        raise ValueError("Use fixed windows for quantiles")
    model = regression(
        estimator,
        strategy=strategy,
        calendar=calendar,
        scale=scale,
        scale_inputs=scale_inputs,
        training_budget=training_budget,
    )
    return dataclasses.replace(model, spec=pooled_features.Features(spec))
