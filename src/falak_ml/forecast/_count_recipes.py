# SPDX-License-Identifier: SUL-1.0
"""Portable recipes for pooled count models."""

import functools

from sklearn import base

from falak_ml.forecast import _pooled
from falak_ml.forecast import catalog

NAMES = ("poisson", "hurdle", "negative_binomial")
_POISSON = type(catalog.poisson_model())
TYPES = (_POISSON, type(catalog.hurdle_model()))
_HURDLE = catalog.hurdle_model().train.func
_NEGATIVE_BINOMIAL = catalog.negative_binomial_model().train.func


def _same(actual, expected):
    """Checks nested estimator types, steps and configuration."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, base.BaseEstimator):
        return _same(
            actual.get_params(deep=False), expected.get_params(deep=False)
        )
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(
            _same(left, right) for left, right in zip(actual, expected)
        )
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same(actual[key], value) for key, value in expected.items()
        )
    return actual == expected


def _factory(recipe):
    """Recognizes the public factories without serializing a callable."""
    if isinstance(recipe, _POISSON):
        return "poisson", dict(strategy=recipe.model.strategy)
    train = recipe.train
    if not isinstance(train, functools.partial) or train.args:
        raise ValueError("Expected a built-in count fitting function")
    if train.func is _HURDLE:
        return "hurdle", {}
    if train.func is _NEGATIVE_BINOMIAL:
        return "negative_binomial", dict(
            dispersion=train.keywords["dispersion"],
            penalty=train.keywords["penalty"],
        )
    raise ValueError("Unsupported count fitting function")


def supports_weight(recipe):
    """Checks every estimator that a count recipe fits to weighted rows."""
    if not isinstance(recipe, TYPES):
        return False
    if isinstance(recipe, _POISSON):
        return _pooled.supports_weight(recipe.model.estimator.estimator)
    options = getattr(recipe.train, "keywords", {})
    if getattr(recipe.train, "func", None) is _HURDLE:
        learners = options["occurrence"], options["rate"].estimator
        return all(map(_pooled.supports_weight, learners))
    return getattr(recipe.train, "func", None) is _NEGATIVE_BINOMIAL


def supports_leads(recipe):
    """Checks that a count recipe fits each lead to its own known inputs."""
    return isinstance(recipe, TYPES) and recipe.model.strategy != "recursive"


def describe(recipe, *, distribution=False):
    """Records settings only if rebuilding the recipe preserves its fit."""
    if distribution and recipe.levels is None:
        raise ValueError("Expected a quantile or sample forecast")
    if not distribution and (
        recipe.levels is not None or recipe.seed is not None
    ):
        raise ValueError("Expected a point forecast")
    name, options = _factory(recipe)
    poisson = name == "poisson"
    point = recipe.model if poisson else recipe
    options.update(
        lags=point.spec.lags,
        windows=point.spec.windows,
        ewm=point.spec.ewm,
        calendar=point.calendar,
    )
    default = catalog.model(name, **options)
    if poisson:
        if point.scale or not _same(point.estimator, default.model.estimator):
            raise ValueError("Expected default Poisson estimator")
        default = default.model
    else:
        expected = default.train.keywords.copy()
        if distribution and name == "hurdle":
            options["dispersion"] = recipe.train.keywords["dispersion"]
            expected["dispersion"] = options["dispersion"]
        if not _same(recipe.train.keywords, expected):
            raise ValueError("Expected default count estimators")
    if point.spec != default.spec:
        raise ValueError("Unsupported count features")
    return name, options
