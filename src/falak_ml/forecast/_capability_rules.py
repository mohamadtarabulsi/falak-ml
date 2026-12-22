# SPDX-License-Identifier: SUL-1.0
"""Configuration rules for the Falak point forecast catalog."""

from typing import Any

from falak_ml.forecast import _booster_archive
from falak_ml.forecast import _count_recipes
from falak_ml.forecast import _local_minimum
from falak_ml.forecast import _local_recipes
from falak_ml.forecast import _pooled
from falak_ml.forecast import _sklearn_archive
from falak_ml.forecast import catalog
from falak_ml.forecast import hub
from falak_ml.forecast import persistence

_STATE_SPACE = {"sarimax", "varmax", "state_space_arima", "state_space_varima"}
_CHECKPOINTS = {
    "chronos",
    "patchtstfm",
    "t0",
    "timesfm",
    "timesfm3",
    "tirex",
    "tirex2",
    "toto",
    "toto1",
}
_FINETUNE = {"chronos", "t0", "patchtstfm", "timesfm", "tirex2", "toto1"}
# Checkpoints that also read inputs without future values.
_PAST = {"t0", "timesfm3", "tirex2"}
_RESTRICTED = {"tirex", "timesfm3"}
_PORTABLE = {"ridge", "lasso", "elastic_net", "forest", "random_forest"}
_LOCAL_KNOWN = {
    "arima",
    "auto_arima",
    "auto_mfles",
    "decomposable",
    "mfles",
    "kernel_npts",
    "prophet",
}


def _local(name: str, recipe: Any) -> dict:
    """Checks the actual serialized local subset accepted by Predictor."""
    supported = _local_recipes.is_local(recipe)
    settings = _local_recipes.encode(recipe)["parameters"] if supported else {}
    extra = {"bats": "tbats", "tbats": "tbats", "prophet": "prophet"}
    draws = {
        "kalman",
        "kernel_npts",
        "npts",
        "holt_winters",
        "arima",
        "auto_arima",
        "prophet",
    }
    sampler = f"{name}_samples" if name in draws else None
    native = name in {"arima", "auto_arima", "npts", "kernel_npts"}
    intermittent = name in catalog.sparse.METHODS
    return dict(
        family="intermittent" if intermittent else "local",
        extra=extra.get(name, "forecast"),
        known=name in _LOCAL_KNOWN,
        predictor=supported,
        persistence=supported,
        refit=True,
        samples=sampler,
        quantiles=f"{name}_quantiles" if native else sampler,
        _minimum=_local_minimum.resolve(name, recipe, settings),
        notes=("Requires nonnegative targets.",) if intermittent else (),
    )


def _checkpoint(name: str, options: dict) -> dict:
    """Reports joint and exogenous support without opening a checkpoint."""
    required = options.get("covariates", False)
    published = "hub_model" if name in hub.NAMES else None
    factories = " or ".join(filter(None, (published, "checkpoint_model")))
    notes = [
        "Context and forecast limits depend on checkpoint configuration.",
        f"Name the weights with {factories} to save a Predictor. The archive "
        "leaves them out.",
    ]
    if name == "chronos":
        notes.append("Covariates and cross-learning require Chronos-2 or 3.")
    if name == "toto":
        notes.append("Requires Python 3.12 or newer.")
    return dict(
        family="checkpoint",
        predictor=True,
        persistence=True,
        local_checkpoint="checkpoint_model",
        published_checkpoint=published,
        extra=name,
        known=required or name in {"t0", "timesfm3", "tirex2"},
        # Chronos is as content with past inputs alone.
        requires_known=required and name != "chronos",
        past=name in _PAST or name == "chronos" and required,
        joint=options.get("joint", False)
        or options.get("cross_learning", False),
        quantiles=f"{name}_quantiles",
        finetune=f"finetune_{name}" if name in _FINETUNE else None,
        restricted=name in _RESTRICTED,
        notes=tuple(notes),
    )


def _portable(name: str, recipe: Any) -> bool:
    """Checks archive support for configured kernels and booster settings."""
    if getattr(recipe.spec, "transforms", ()):
        return False
    if name in _PORTABLE:
        return True
    if name == "lag_regression":
        try:
            persistence.linear_steps(recipe.estimator)
            return True
        except ValueError:
            pass
    try:
        return (
            _sklearn_archive.describe(recipe.estimator) is not None
            or _booster_archive.describe(recipe.estimator) is not None
        )
    except (TypeError, ValueError, OverflowError):
        return False


def _learned(name: str, recipe: Any) -> dict:
    """Inspects the resolved strategy or network including factory defaults."""
    shared = dict(known=True, past=True, static=True, categorical=True)
    if name in catalog.NEURAL_MODELS:
        samples = "neural_samples" if recipe.likelihood else None
        quantile = recipe.likelihood == "quantile"
        return dict(
            **shared,
            family="neural",
            predictor=not recipe.output_chunk_shift,
            max_horizon=(
                recipe.block_size if recipe.output_chunk_shift else None
            ),
            packages=("torch",),
            persistence=True,
            sample_weight=True,
            lookback=recipe.context,
            _minimum=_local_minimum.neural(recipe),
            samples=samples,
            quantiles="neural_quantiles" if quantile else samples,
        )
    recursive = recipe.strategy == "recursive"
    forest = name in {"forest", "random_forest"}
    return dict(
        **shared,
        family="regression",
        predictor=True,
        samples="forest_samples" if forest and recursive else None,
        quantiles="forest_quantiles" if forest and not recursive else None,
        persistence=_portable(name, recipe),
        sample_weight=_pooled.supports_weight(recipe.estimator),
        known_by_horizon=not recursive,
        lookback=recipe.spec.width,
        strategy=recipe.strategy,
        _minimum=recipe.spec.width + int(recursive),
        _add_leads=not recursive,
    )


def _counts(name: str, recipe: Any) -> dict:
    """Reports point recipes and matching distribution factories separately."""
    poisson = name == "poisson"
    base = recipe.model if poisson else recipe
    strategy = base.strategy if poisson else "direct"
    recursive = strategy == "recursive"
    portable = _local_recipes.is_local(recipe)
    return dict(
        family="count",
        predictor=portable,
        persistence=portable,
        refit=True,
        known=True,
        sample_weight=_count_recipes.supports_weight(recipe),
        known_by_horizon=not recursive,
        lookback=base.spec.width,
        strategy=strategy,
        _minimum=_local_minimum.resolve(name, recipe, {}),
        samples=f"{name}_samples" if recursive or not poisson else None,
        quantiles=None if recursive else f"{name}_quantiles",
        notes=("Requires nonnegative integer targets.",),
    )


def _state(name: str, recipe: Any) -> dict:
    """Distinguishes scalar and vector state-space specifications."""
    joint = name in {"varmax", "state_space_varima"}
    supported = _local_recipes.is_local(recipe)
    # Use the smallest compatible panel and exogenous design.
    return dict(
        _minimum=_local_minimum.state(recipe),
        family="state_space",
        extra="diagnostics",
        predictor=supported,
        persistence=supported,
        refit=True,
        joint=joint,
        min_series=2 if joint else 1,
        known=recipe.covariates,
        requires_known=recipe.covariates,
        samples="state_space_samples",
        quantiles="state_space_quantiles",
        notes=(
            ("Known features must be shared across series.",) if joint else ()
        ),
    )


def describe(name: str, options: dict[str, Any]) -> dict:
    """Resolves a named candidate without fitting or accepting license terms."""
    if not isinstance(name, str):
        raise ValueError("Expected a forecast model name.")
    if name in _RESTRICTED and not options:
        return _checkpoint(name, options)
    recipe = catalog.model(name, **options)
    if name in _STATE_SPACE:
        return _state(name, recipe)
    if name in _CHECKPOINTS:
        return _checkpoint(name, options)
    if name == "varima":
        return dict(
            _minimum=_local_minimum.resolve(
                name, recipe, _local_recipes.encode(recipe)["parameters"]
            ),
            family="vector",
            predictor=True,
            persistence=True,
            joint=True,
            min_series=2,
            known=True,
            samples="varima_samples",
            refit=True,
        )
    if name == "kalman" and options.get("system") is not None:
        count = len(options["system"].observation)
        supported = _local_recipes.is_local(recipe)
        return dict(
            family="state_space",
            predictor=supported,
            persistence=supported,
            refit=True,
            _minimum=1,
            joint=count > 1,
            min_series=count,
            max_series=count,
            samples="kalman_samples",
            quantiles="kalman_samples",
            notes=("Series must match the supplied system exactly.",),
        )
    if name == "pretrained":
        return dict(
            family="pretrained",
            predictor=True,
            persistence=True,
            _minimum=_local_minimum.resolve(name, recipe, {}),
            lookback=recipe.weights.shape[0],
        )
    if name == "demand":
        return dict(
            family="demand",
            predictor=True,
            persistence=True,
            refit=True,
            lookback=28,
            _minimum=_local_minimum.resolve(name, recipe, {}),
            notes=("Requires nonnegative targets at daily frequency.",),
        )
    if name in _count_recipes.NAMES:
        return _counts(name, recipe)
    if name == "direction":
        return dict(
            family="classification",
            predictor=True,
            persistence=True,
            strategy="direct",
            refit=True,
            known=True,
            lookback=recipe.spec.width,
            _minimum=_local_minimum.resolve(name, recipe, {}),
        )
    if name in catalog.NEURAL_MODELS or hasattr(recipe, "strategy"):
        return _learned(name, recipe)
    return _local(name, recipe)
