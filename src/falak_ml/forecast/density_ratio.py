# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Nixtla MLForecast 1.1.0, Apache License 2.0.
# Source: mlforecast/conformal_prediction.py (estimate_density_ratio and
# _build_clf).
# Modified to check one row per series, scale features inside each fold,
# correct the odds for the panel sizes and report every fold and estimate.
"""Estimate a covariate density ratio using held-out series."""

import numbers

import numpy as np
import pandas as pd
from sklearn import ensemble
from sklearn import linear_model
from sklearn import model_selection
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.forecast import _validation


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    """Requires one fully observed feature vector per series."""
    if (
        not isinstance(frame, pd.DataFrame)
        or frame.empty
        or not frame.columns.is_unique
        or "unique_id" not in frame
        or len(frame.columns) < 2
    ):
        raise ValueError(
            "Supply unique_id and distinct numeric feature columns"
        )
    ids = frame["unique_id"]
    if ids.isna().any() or not ids.is_unique:
        raise ValueError("Supply one unique_id per series without missing IDs")
    result = frame.set_index("unique_id")
    for dtype in result.dtypes:
        if not pd.api.types.is_numeric_dtype(
            dtype
        ) or pd.api.types.is_complex_dtype(dtype):
            raise ValueError("Use real numeric features for density ratios")
    if not np.isfinite(result.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("Density ratio features must be finite")
    return result


def _classifier(estimator: str):
    """Fits all transformations on each training split."""
    if estimator == "logistic":
        return pipeline.make_pipeline(
            preprocessing.StandardScaler(),
            linear_model.LogisticRegression(max_iter=1000, tol=1e-10),
        )
    if estimator == "gradient_boosting":
        return ensemble.GradientBoostingClassifier(
            n_estimators=50, max_depth=2, random_state=0
        )
    raise ValueError("Use logistic or gradient_boosting for estimator")


def estimate_density_ratio(
    source: pd.DataFrame,
    target: pd.DataFrame,
    *,
    estimator: str = "logistic",
    cv: int = 5,
    clip_quantile: float | None = 0.99,
) -> pd.DataFrame:
    """Estimates target-to-source density ratios from covariates alone.

    Provide one row per unique_id in each disjoint panel, with matching
    numeric columns measured before calibration. Source and target rows
    both receive predictions from a classifier trained on other series.
    Odds are corrected for the domain proportions in that training split.
    Set clip_quantile=None to omit the cap on large source weights.

    Returns:
        A table in input order with fold number, out-of-fold target
        probability, untrimmed ratio and the weight used for each series.
        Only source weights are capped. Target weights retain their full
        mass when testing whether a finite conformal limit is available.
    """
    left, right = _features(source), _features(target)
    cv = _validation.positive(cv, "cv")
    if cv < 2 or cv > min(len(source), len(target)):
        raise ValueError("cv must be between 2 and the smaller panel size")
    if clip_quantile is not None and (
        not isinstance(clip_quantile, numbers.Real)
        or isinstance(clip_quantile, (bool, np.timedelta64))
        or not 0 < clip_quantile <= 1
    ):
        raise ValueError("clip_quantile must be in (0, 1]")
    if not left.index.intersection(right.index).empty:
        raise ValueError("Source and target IDs must be disjoint")
    if set(left.columns) != set(right.columns):
        raise ValueError("Both panels must have matching feature names")
    matrix = pd.concat([left, right.loc[:, left.columns]])
    values = matrix.to_numpy(dtype=float)
    labels = np.arange(len(matrix)) >= len(left)
    splits = model_selection.StratifiedKFold(
        n_splits=cv, shuffle=True, random_state=0
    )
    folds = np.empty(len(labels), dtype=int)
    probability = np.empty(len(labels))
    ratio = np.empty(len(labels))
    for fold, (train, test) in enumerate(splits.split(values, labels)):
        model = _classifier(estimator)
        model.fit(values[train], labels[train])
        predicted = model.predict_proba(values[test])[:, 1]
        if not np.isfinite(predicted).all():
            raise ValueError("Nonfinite target probability")
        folds[test] = fold
        probability[test] = predicted
        p = np.clip(predicted, 1e-12, 1 - 1e-12)
        prior = labels[train].mean()
        ratio[test] = (p / (1 - p)) * ((1 - prior) / prior)

    weights = ratio.copy()
    if clip_quantile is not None:
        cap = np.quantile(weights[~labels], clip_quantile)
        weights[~labels] = np.minimum(weights[~labels], cap)
    return pd.DataFrame(
        {
            "unique_id": matrix.index,
            "domain": np.where(labels, "target", "source"),
            "fold": folds,
            "target_probability": probability,
            "density_ratio": ratio,
            "weight": weights,
        }
    )
