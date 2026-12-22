# SPDX-License-Identifier: SUL-1.0
"""Read factory settings back from decomposition and direction recipes."""

import dataclasses

from falak_ml.forecast import catalog


def bats(fields):
    """Keeps only explicit numeric, boolean and calendar settings."""
    settings = fields["settings"].copy()
    allowed = {
        "use_box_cox",
        "box_cox_bounds",
        "use_trend",
        "use_damped_trend",
        "use_arma_errors",
        "show_warnings",
        "n_jobs",
    }
    name = fields["family"].lower()
    periods = settings.pop("seasonal_periods") or ()
    options = dict(periods=periods, **settings)
    if not settings.keys() <= allowed:
        raise ValueError("Unsupported provider settings for local predictor")
    return name, options


def boosted_seasons(recipe):
    """Describes fixed settings or the default automatic search grid."""
    if recipe.search is None:
        (fixed,) = recipe.grid
        return "mfles", dict(
            periods=recipe.periods, **dataclasses.asdict(fixed)
        )
    if recipe.grid != catalog.auto_mfles().grid:
        raise ValueError("Custom MFLES search grids are unsupported")
    return "auto_mfles", {
        "periods": recipe.periods,
        "test_size": recipe.search.width,
        "windows": recipe.search.windows,
        "step": recipe.search.stride,
        "metric": recipe.search.metric,
    }


def direction(recipe):
    """Stores the feature choices for the built-in classifier only."""
    params = dict(
        lags=recipe.spec.lags,
        windows=recipe.spec.windows,
        calendar=recipe.calendar,
    )
    default = catalog.direction_model(**params)
    if (
        type(recipe.estimator) is not type(default.estimator)
        or recipe.spec != default.spec
        or recipe.estimator.get_params() != default.estimator.get_params()
    ):
        raise ValueError("Expected default direction classifier")
    return "direction", params
