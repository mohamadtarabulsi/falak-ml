# SPDX-License-Identifier: SUL-1.0
"""Encode quantile and path recipes as bounded, data-only specifications."""

import dataclasses
import math

from sklearn import ensemble

from falak_ml.forecast import _archive_layout
from falak_ml.forecast import forest_distribution as forest
from falak_ml.forecast.persistence_schema import (
    _fields,
    _sequence,
    _model,
    _description,
    _integer,
)
from falak_ml.forecast.forest_distribution import _Forecast
from falak_ml.forecast import _count_distributions
from falak_ml.forecast import _count_recipes
from falak_ml.forecast import _local_recipes
from falak_ml.forecast import _predictor_models
from falak_ml.forecast import _quantile_candidates as candidates
from falak_ml.forecast import _local_distributions
from falak_ml.forecast import _validation
from falak_ml.forecast import hub
from falak_ml.forecast import transforms
from falak_ml.forecast.regression import _Regression
from falak_ml.forecast._recursive_quantiles import Recursive
from falak_ml.forecast.masked_tabular import _MaskedTabular
from falak_ml.forecast.probabilistic import _QuantileRegression
from falak_ml.forecast.probabilistic import quantile_regression

_FORESTS = {
    "RandomForestRegressor": ensemble.RandomForestRegressor,
    "ExtraTreesRegressor": ensemble.ExtraTreesRegressor,
}
# Boosted trees by the name under which they keep their probability.
_BOOSTERS = {
    "alpha": ensemble.GradientBoostingRegressor,
    "quantile": ensemble.HistGradientBoostingRegressor,
}
_MAX_PATHS = 100_000
_MAX_LEVELS = 256
_MAX_FEATURES = 4096


def _parameters(estimator, supported):
    """Requires an exact class and a deterministic, unfitted recipe."""
    if type(estimator) not in supported:
        raise ValueError("Unsupported quantile estimator")
    return estimator.get_params(deep=False)


def _common(models):
    """Describes the features that every quantile level shares."""
    if not all(isinstance(model, _Regression) for model in models):
        raise ValueError("Saving requires native quantile or forest recipes")
    spec = _description(models[0])
    if any(_description(model) != spec for model in models):
        raise ValueError("Expected common regression features")
    return spec


def _is_masked(recipe):
    """Finds masked trees, alone or on values divided by their mean size."""
    # pylint: disable=protected-access,unidiomatic-typecheck
    if isinstance(recipe, transforms._Transform):
        if recipe != transforms.transform(recipe.model, scale="mean_abs"):
            return False
        recipe = recipe.model
    return type(recipe) is _QuantileRegression and all(
        isinstance(model, _MaskedTabular) for model in recipe.models
    )


def _masked_settings(models):
    """Describes the lags and leads that every quantile level shares."""
    names = ("lags", "seed", "calendar", "latest", "max_samples")
    settings = {name: getattr(models[0], name) for name in names}
    for model in models:
        if {name: getattr(model, name) for name in names} != settings:
            raise ValueError("Expected common masked features")
    return settings


def _encode_masked(recipe):
    """Describes masked trees and how they scale each series."""
    # pylint: disable-next=protected-access
    scaled = isinstance(recipe, transforms._Transform)
    inner = recipe.model if scaled else recipe
    return dict(
        kind="masked",
        scaled=scaled,
        spec=_masked_settings(inner.models),
        levels=inner.levels.tolist(),
        parameters=[
            _parameters(model.estimator, _BOOSTERS.values())
            for model in inner.models
        ],
    )


def _masked(info, requested):
    """Restores masked trees after bounding their size."""
    _fields(info, "kind scaled spec levels parameters")
    _fields(info["spec"], "lags seed calendar latest max_samples")
    options = dict(info["spec"], lags=_sequence(info["spec"]["lags"]))
    if len(options["lags"]) > _MAX_FEATURES or info["scaled"] not in (
        True,
        False,
    ):
        raise ValueError("Too many features or an invalid scale")
    levels = _bounded(info["levels"], requested)
    model = quantile_regression(
        levels,
        strategy="masked",
        estimator_factory=_estimators(info, levels).__getitem__,
        **options,
    )
    if info["scaled"]:
        model = transforms.transform(model, scale="mean_abs")
    return model, ("quantile", tuple(levels))


def encode(recipe):
    """Keeps every parameter and discards arbitrary estimator factories."""
    if _is_masked(recipe):
        return _encode_masked(recipe)
    if isinstance(recipe, candidates.Training):
        return dict(
            encode(recipe.recipe),
            inputs=dict(
                sample_weight=recipe.sample_weight,
                known_by_horizon=recipe.known_by_horizon,
            ),
        )
    if isinstance(recipe, candidates.Calibrated):
        point = recipe.model
        if type(point) is _Regression:  # pylint: disable=unidiomatic-typecheck
            spec = _description(point)
            parameters = _predictor_models.encode(point)
        else:
            spec = None
            parameters = _local_recipes.encode(point)
        return dict(
            kind="calibrated",
            spec=spec,
            parameters=parameters,
            windows=recipe.windows,
        )
    if type(recipe) in (_QuantileRegression, Recursive):
        models = recipe.models
        return dict(
            kind="boosted",
            spec=_common(models),
            levels=recipe.levels.tolist(),
            parameters=[
                _parameters(model.estimator, _BOOSTERS.values())
                for model in models
            ],
            paths=getattr(recipe, "paths", None),
            seed=getattr(recipe, "seed", None),
        )
    if type(recipe) in (_Forecast,):
        estimator = recipe.model.estimator
        sampled = recipe.model.strategy == "recursive"
        return dict(
            kind=type(estimator).__name__,
            spec=_description(recipe.model),
            levels=None if sampled else recipe.levels.tolist(),
            parameters=_parameters(estimator, _FORESTS.values()),
            paths=len(recipe.levels) if sampled else None,
            seed=recipe.seed if sampled else None,
        )
    if isinstance(recipe, hub.HubModel):
        return dict(kind="hub", parameters=recipe.arguments())
    if type(recipe) in _count_recipes.TYPES:
        return _count_distributions.encode(recipe)
    return _local_distributions.encode(recipe)


def _estimator(factory, params):
    """Accepts only scalar arguments to known regression constructors."""
    if not isinstance(params, dict) or set(params) != set(
        factory().get_params()
    ):
        raise ValueError("Invalid estimator parameter names")
    if any(
        type(value) not in (int, float, str, bool, type(None))
        or (isinstance(value, float) and not math.isfinite(value))
        for value in params.values()
    ):
        raise ValueError("Expected scalar estimator settings")
    seed = params["random_state"]
    if not _integer(seed) or not 0 <= seed < 2**32:
        raise ValueError("Specify an integer estimator random_state for saving")
    trees = params.get("n_estimators", params.get("max_iter"))
    if _validation.positive(trees, "trees") > 10000:
        raise ValueError("Too many trees")
    depth = params["max_depth"]
    if depth is not None and _validation.positive(depth, "max_depth") > 512:
        raise ValueError("Invalid tree depth")
    jobs = params.get("n_jobs")
    if jobs is not None and (not _integer(jobs) or jobs != 1):
        raise ValueError("Use n_jobs=1 or None for saved forest recipes")
    estimator = factory(**params)
    estimator._validate_params()  # pylint: disable=protected-access
    return estimator


def _bounded(values, requested):
    """Checks stored levels, which must include the requested ones."""
    levels = _validation.levels(values)
    if (
        levels is None
        or len(levels) > _MAX_LEVELS
        or sorted(levels) != list(levels)
        or not set(requested).issubset(levels)
    ):
        raise ValueError("Invalid saved quantile levels")
    return levels


def _estimators(info, levels):
    """Associates each fitted loss with its exact probability."""
    params = _sequence(info["parameters"])
    estimators = {}
    for level, settings in zip(levels, params, strict=True):
        found = isinstance(settings, dict) and "quantile" in settings
        name = "quantile" if found else "alpha"
        estimator = _estimator(_BOOSTERS[name], settings)
        if estimator.loss != "quantile" or settings[name] != level:
            raise ValueError("Expected quantile loss at the declared level")
        estimators[level] = estimator
    return estimators


def _boosted(info, levels, options):
    """Restores one boosted tree model per level."""
    estimators = _estimators(info, levels)
    return quantile_regression(
        levels,
        estimator_factory=estimators.__getitem__,
        paths=info["paths"],
        seed=info["seed"],
        **options,
    )


def _calibrated(info):
    """Bounds warmup and accepts canonical local or point models."""
    _fields(info, "kind windows spec parameters")
    windows = _validation.positive(info["windows"], "calibration_windows")
    if windows > 100_000:
        raise ValueError("Too many calibration windows")
    params = info["parameters"]
    if info["spec"] is None:
        model = _local_recipes.decode(params)
    else:
        model = _model(info["spec"])
        if sum(_archive_layout.widths(model)) > _MAX_FEATURES:
            raise ValueError("Too many calibration features")
        _fields(params, "name parameters scale")
        if params["name"] in _FORESTS and params["scale"] is None:
            estimator = _estimator(
                _FORESTS[params["name"]], params["parameters"]
            )
            model = dataclasses.replace(model, estimator=estimator)
        elif params != _predictor_models.encode(model):
            raise ValueError(
                "Only default or forest point estimators can be saved"
            )
    return candidates.Calibrated(model, windows)


def _hub(info, requested):
    """Rebuilds a published model without downloading its weights."""
    _fields(info, "kind parameters")
    model = hub.hub_model(**info["parameters"])
    if model.quantiles is None or not set(requested) <= set(model.quantiles):
        raise ValueError("Invalid saved quantile levels")
    return model, ("quantile", model.quantiles)


def validate_inputs(models, options):
    """Checks that every managed candidate uses the same predictor inputs."""
    settings = set()
    for model in models.values():
        if isinstance(model, candidates.Training):
            model.check(options)
            settings.add((model.sample_weight, model.known_by_horizon))
        else:
            settings.add(None)
    if len(settings) > 1:
        raise ValueError("Inconsistent predictor training inputs")


def decode(info, requested):
    """Restores at most one layer of predictor-specific training settings."""
    if not isinstance(info, dict) or "inputs" not in info:
        return _decode(info, requested)
    spec = info.copy()
    inputs = spec.pop("inputs")
    _fields(inputs, "sample_weight known_by_horizon")
    plan = []
    for item in _sequence(inputs["known_by_horizon"]):
        lead, names = _sequence(item)
        if not _integer(lead):
            raise ValueError("Invalid known_by_horizon lead")
        plan.append((lead, _sequence(names)))
    recipe, signature = _decode(spec, requested)
    model = candidates.Training(recipe, inputs["sample_weight"], tuple(plan))
    return model, signature


def _options(spec):
    """Reads the regression features and bounds how many a file may ask for."""
    if spec["kind"] != "regression":
        raise ValueError("Expected native regression features")
    # The model turns stored settings, such as the budget, into objects again.
    budget = _model(spec).training_budget
    options = {k: v for k, v in spec.items() if k != "kind"}
    options["training_budget"] = budget
    if sum(len(options[k]) for k in ("lags", "windows", "ewm")) > _MAX_FEATURES:
        raise ValueError("Too many features")
    return options


def _forest_paths(info, levels, options):
    """Restores a recursive forest, which forecasts whole sample paths."""
    if levels is not None:
        raise ValueError("Expected sampled paths without levels")
    options.pop("strategy")
    paths = info["paths"]
    model = forest.forest_samples(
        samples=paths,
        seed=info["seed"],
        estimator=_estimator(_FORESTS[info["kind"]], info["parameters"]),
        **options,
    )
    return model, ("sample", tuple(range(paths)))


def _marginal(info, levels, options):
    """Restores boosted trees or a direct forest for separate levels."""
    kind = info["kind"]
    sampling = [info[key] is not None for key in ("paths", "seed")]
    if kind == "boosted":
        if options["strategy"] == "recursive" and not all(sampling):
            raise ValueError("Missing recursive sample configuration")
        return _boosted(info, levels, options)
    if kind in _FORESTS and not any(sampling):
        estimator = _estimator(_FORESTS[kind], info["parameters"])
        return forest.forest_quantiles(levels, estimator=estimator, **options)
    raise ValueError("Unsupported quantile recipe")


def _regression_quantiles(info, requested):
    """Restores a recipe on regression features after bounding its size."""
    _fields(info, "kind spec levels paths parameters seed")
    options = _options(info["spec"])
    paths = _validation.optional(info["paths"], "paths")
    if paths is not None and paths > _MAX_PATHS:
        raise ValueError("Too many sample paths")
    levels = _validation.levels(info["levels"])
    if info["kind"] in _FORESTS and options["strategy"] == "recursive":
        return _forest_paths(info, levels, options)
    levels = _bounded(levels, requested)
    return _marginal(info, levels, options), ("quantile", tuple(levels))


def _decode(info, requested):
    """Restores only native, validated recipes and their distribution labels."""
    kind = info.get("kind") if isinstance(info, dict) else None
    if kind == "calibrated":
        return _calibrated(info), ("quantile", tuple(requested))
    if kind == "hub":
        return _hub(info, requested)
    if kind == "masked":
        return _masked(info, requested)
    if kind == "local_distribution":
        return _local_distributions.decode(info, requested)
    if kind == "counts":
        return _count_distributions.decode(info, requested)
    return _regression_quantiles(info, requested)
