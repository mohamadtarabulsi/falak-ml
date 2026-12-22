# SPDX-License-Identifier: SUL-1.0
"""Chronological, release-aware validation for probability classifiers."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from sklearn import base
from sklearn import ensemble
from sklearn.utils import validation as checks

from falak_ml.forecast import _validation


@dataclasses.dataclass(frozen=True)
class Validated:
    """Configuration cloned independently for each lead and issue date."""

    estimator: base.BaseEstimator
    validation: int
    patience: int | None


def validated_classifier(
    estimator: base.BaseEstimator,
    *,
    validation: int,
    patience: int | None = None,
) -> Validated:
    """Reserves the last eligible forecast origins for inner validation.

    Args:
        estimator: Classifier with predict_proba and explicit validation
            arguments on fit. Pass this recipe wherever a classification
            forecast accepts an estimator.
        validation: Number of distinct forecast origins to reserve per lead.
            All series sharing an origin stay together. Labels and conditional
            inputs released on or after the first reserved origin are excluded
            from training.
        patience: Optional rounds without improvement before early stopping.
            Supported by histogram gradient boosting, LightGBM and CatBoost.

    Returns:
        A recipe that retains the prefix-trained estimator for forecasting.
        Outer backtests still evaluate unseen labels.

    Raises:
        ValueError: If the estimator lacks the requested validation interface.
    """
    length = _validation.positive(validation, "validation")
    if patience is not None:
        patience = _validation.positive(patience, "patience")
    if not supported(estimator):
        raise ValueError("Supply a classifier with predict_proba")
    if not (
        _pair(estimator, "X_val", "y_val")
        or _pair(estimator, "eval_X", "eval_y")
        or checks.has_fit_parameter(estimator, "eval_set")
    ):
        raise ValueError(
            "Classifier fit needs an explicit validation interface"
        )
    if patience is not None and not (
        isinstance(estimator, ensemble.HistGradientBoostingClassifier)
        or native_categories(estimator)
    ):
        raise ValueError("Unsupported patience for this classifier")
    return Validated(estimator, length, patience)


def unwrap(recipe: Any) -> Any:
    """Returns the estimator template for capability checks and reporting."""
    return recipe.estimator if isinstance(recipe, Validated) else recipe


def _pair(model, x_key: str, y_key: str) -> bool:
    return checks.has_fit_parameter(model, x_key) and checks.has_fit_parameter(
        model, y_key
    )


def _lightgbm(model) -> bool:
    return any(
        parent.__module__.startswith("lightgbm.")
        for parent in type(model).__mro__
    )


def _catboost(model) -> bool:
    return any(
        parent.__module__.startswith("catboost.")
        and parent.__name__ == "CatBoostClassifier"
        for parent in type(model).__mro__
    )


def supported(model: object) -> bool:
    """Recognizes cloneable classifiers with class probabilities."""
    return callable(getattr(model, "predict_proba", None)) and (
        _catboost(model)
        or isinstance(model, base.BaseEstimator)
        and base.is_classifier(model)
    )


def native_categories(model: object) -> bool:
    """Checks for classifiers with native nominal feature support."""
    return _lightgbm(model) or _catboost(model)


def matrix(
    model: object,
    values: np.ndarray,
    columns: abc.Mapping[int, tuple[np.ndarray, int]] | None = None,
) -> np.ndarray | pd.DataFrame:
    """Keeps native feature types consistent across fit and prediction."""
    if _lightgbm(model) or columns:
        keys = [f"feature_{i}" for i in range(values.shape[1])]
        frame = pd.DataFrame(values, columns=keys, copy=True)
        for index, (codes, size) in (columns or {}).items():
            frame[keys[index]] = (
                pd.Categorical.from_codes(codes, categories=range(size))
                if _lightgbm(model)
                else codes
            )
        return frame
    return values.copy()


def categorical_options(
    model: object, features: np.ndarray | pd.DataFrame
) -> dict[str, list[str]]:
    """Declares integer-coded nominal fields to CatBoost explicitly."""
    if _catboost(model) and isinstance(features, pd.DataFrame):
        return {"cat_features": list(features.select_dtypes("integer").columns)}
    return {}


@dataclasses.dataclass(frozen=True)
class Split:
    """A strictly purged prefix and an untouched trailing group of origins."""

    train: np.ndarray
    valid: np.ndarray
    report: dict[str, Any]


def split(
    recipe: Validated,
    origins: np.ndarray,
    released: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray | None,
) -> Split:
    """Assigns examples to training, purge or validation by publication time."""
    dates = np.unique(origins)
    if len(dates) <= recipe.validation:
        raise ValueError("Too few eligible origins before validation")
    cutoff = dates[-recipe.validation]
    valid = origins >= cutoff
    train = ~valid & (released < cutoff)
    if not train.any():
        raise ValueError("No released training labels before validation")
    if not np.isin(labels[valid], labels[train]).all():
        raise ValueError("Validation includes a class absent from training")
    summary = {
        "training_end": pd.Timestamp(origins[train].max()),
        "last_release": pd.Timestamp(released[train].max()),
        "validation_start": pd.Timestamp(cutoff),
        "validation_end": pd.Timestamp(dates[-1]),
        "training_rows": int(train.sum()),
        "purged_rows": int((~train & ~valid).sum()),
        "validation_rows": int(valid.sum()),
        "training_weight": float(
            weights[train].sum() if weights is not None else train.sum()
        ),
        "validation_weight": float(
            weights[valid].sum() if weights is not None else valid.sum()
        ),
    }
    return Split(train, valid, summary)


def options(
    model: base.BaseEstimator,
    recipe: Validated,
    x_val: np.ndarray | pd.DataFrame,
    y_val: np.ndarray,
    weights: np.ndarray | None,
) -> dict[str, Any]:
    """Routes holdout data without silently dropping validation weights."""
    if _catboost(model):
        if weights is None:
            params = {"eval_set": (x_val, y_val)}
        else:
            import catboost  # pylint: disable=import-outside-toplevel

            params = {
                "eval_set": catboost.Pool(
                    x_val,
                    y_val,
                    weight=weights,
                    **categorical_options(model, x_val),
                )
            }
        if recipe.patience is not None:
            params["early_stopping_rounds"] = recipe.patience
        return params
    if _pair(model, "X_val", "y_val"):
        params = {"X_val": x_val, "y_val": y_val}
        weight_key = "sample_weight_val"
    else:
        if _pair(model, "eval_X", "eval_y"):
            params = {"eval_X": x_val, "eval_y": y_val}
        else:
            params = {"eval_set": [(x_val, y_val)]}
        weight_key = (
            "eval_sample_weight"
            if checks.has_fit_parameter(model, "eval_sample_weight")
            else "sample_weight_eval_set"
        )
    if weights is not None:
        if not checks.has_fit_parameter(model, weight_key):
            raise ValueError("Classifier cannot accept validation weights")
        params[weight_key] = (
            weights if weight_key == "sample_weight_val" else [weights]
        )
    if isinstance(model, ensemble.HistGradientBoostingClassifier):
        model.set_params(early_stopping=True)
        if recipe.patience is not None:
            model.set_params(n_iter_no_change=recipe.patience)
    elif recipe.patience is not None:
        import lightgbm  # pylint: disable=import-outside-toplevel

        params["callbacks"] = [
            lightgbm.early_stopping(recipe.patience, verbose=False)
        ]
    return params


def report(heads: tuple[Any, ...]) -> pd.DataFrame:
    """Summarizes training and held-out rows for each validated classifier."""
    rows = []
    for lead, head in enumerate(heads, 1):
        classifier = getattr(head, "classifier", None)
        if classifier is not None and classifier.report is not None:
            rows.append({"horizon": lead, **classifier.report})
    return pd.DataFrame(rows)
