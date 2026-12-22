# SPDX-License-Identifier: SUL-1.0
"""Managed quantiles and sample paths for nonnegative integer panels."""

from falak_ml.forecast import _count_recipes
from falak_ml.forecast import _validation
from falak_ml.forecast import count_regression
from falak_ml.forecast import hurdle
from falak_ml.forecast import negative_binomial as nb
from falak_ml.forecast._statistical_distributions import normalize
from falak_ml.forecast.persistence_schema import _fields, _sequence

_FACTORIES = {
    "poisson": (
        count_regression.poisson_quantiles,
        count_regression.poisson_samples,
        "strategy",
    ),
    "hurdle": (hurdle.hurdle_quantiles, hurdle.hurdle_samples, "dispersion"),
    "negative_binomial": (
        nb.negative_binomial_quantiles,
        nb.negative_binomial_samples,
        "dispersion penalty",
    ),
}


def lineup(levels):
    """Compares conditional inverse CDFs on the same probability grid."""
    return {name: pair[0](levels) for name, pair in _FACTORIES.items()}


def encode(recipe):
    """Records fitted-law settings and the requested kind of output."""
    name, options = _count_recipes.describe(recipe, distribution=True)
    sampled = recipe.seed is not None
    return dict(
        kind="counts",
        name=name,
        parameters=normalize(options),
        levels=None if sampled else recipe.levels.tolist(),
        paths=len(recipe.levels) if sampled else None,
        seed=recipe.seed,
    )


def decode(info, requested):
    """Validates feature counts, probability labels and path limits."""
    _fields(info, "kind name parameters levels paths seed")
    name = info["name"]
    if not isinstance(name, str) or name not in _FACTORIES:
        raise ValueError("Unknown count distribution")
    quantiles, samples, fields = _FACTORIES[name]
    params = info["parameters"]
    _fields(params, "lags windows ewm calendar " + fields)
    width = sum(len(_sequence(params[k])) for k in ("lags", "windows", "ewm"))
    if width > 4096:
        raise ValueError("Too many count features")
    options = params.copy()
    if info["paths"] is None:
        levels = _validation.levels(info["levels"])
        if (
            levels is None
            or len(levels) > 256
            or not set(requested).issubset(levels)
        ):
            raise ValueError("Invalid count quantile levels")
        recipe = quantiles(levels, **options)
        labels = ("quantile", tuple(levels))
    else:
        paths = _validation.positive(info["paths"], "paths")
        if paths > 100_000:
            raise ValueError("Too many count sample paths")
        options.pop("strategy", None)
        recipe = samples(samples=paths, seed=info["seed"], **options)
        labels = ("sample", tuple(range(paths)))
    if encode(recipe) != info:
        raise ValueError("Inconsistent count distribution settings")
    return recipe, labels
