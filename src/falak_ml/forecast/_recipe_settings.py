# SPDX-License-Identifier: SUL-1.0
"""Read factory settings back from decomposition and direction recipes."""

import dataclasses

from falak_ml.forecast import catalog
from falak_ml.forecast.mfles import FIRST_GRID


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
    if name == "tbats":
        options["engine"] = fields["engine"]
    if not settings.keys() <= allowed:
        raise ValueError("Unsupported provider settings for local predictor")
    return name, options


def boosted_seasons(recipe):
    """Describes fixed settings or the default automatic search grid."""
    if recipe.search is None:
        (fixed,) = recipe.grid
        fields = dataclasses.asdict(fixed)
        for name in ("level_after", "segment"):
            if fields[name] == getattr(type(fixed), name):
                # Files from before this setting existed don't hold it.
                del fields[name]
        return "mfles", dict(periods=recipe.periods, **fields)
    options = {
        "periods": recipe.periods,
        "test_size": recipe.search.width,
        "windows": recipe.search.windows,
        "step": recipe.search.stride,
        "metric": recipe.search.metric,
    }
    if recipe.grid == FIRST_GRID:
        return "auto_mfles", options
    if recipe.grid != catalog.auto_mfles(recipe.periods).grid:
        raise ValueError("Custom MFLES search grids are unsupported")
    return "auto_mfles", dict(options, config=None)


def searched_seasons(**options):
    """Restores an automatic search, or the first grid for an older file."""
    recipe = catalog.auto_mfles(**options)
    if "config" in options:
        return recipe
    return dataclasses.replace(recipe, grid=FIRST_GRID)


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
