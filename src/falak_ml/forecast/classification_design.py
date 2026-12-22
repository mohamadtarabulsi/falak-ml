# SPDX-License-Identifier: SUL-1.0
"""Builds direct classification examples as of each historical origin."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from sklearn import base
from sklearn import ensemble
from sklearn.utils import validation

from falak_ml.forecast import _class_categories as categories
from falak_ml.forecast import _class_lags
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _processors
from falak_ml.forecast import _ragged
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _validation
from falak_ml.forecast import classification_metrics as metrics
from falak_ml.forecast import classifier_validation as cv


def _models(models: abc.Mapping | None) -> dict:
    """Checks that all estimators can return a class distribution."""
    if models is None:
        # Leaves of one row give a chance of zero to states that do happen.
        return {
            "extra_trees": ensemble.ExtraTreesClassifier(
                n_estimators=32, min_samples_leaf=10, random_state=0, n_jobs=1
            )
        }
    if not isinstance(models, abc.Mapping) or not models:
        raise ValueError("Supply a nonempty mapping of named models")
    for name, model in models.items():
        model = cv.unwrap(model)
        if (
            not isinstance(name, str)
            or not name
            or name.strip() != name
            or not name.isprintable()
            or not cv.supported(model)
        ):
            raise ValueError("Expected a named classifier with predict_proba")
    return dict(models)


@dataclasses.dataclass(frozen=True)
class Spec:
    """Holds the fixed output vocabulary and design shared across origins."""

    classes: tuple[str | int, ...]
    models: dict[str, base.BaseEstimator | cv.Validated]
    lags: tuple[int, ...]
    calendar: bool
    sample_weight: str | None
    covariates: _class_lags.History

    @classmethod
    def make(
        cls,
        classes: abc.Sequence[str | int],
        models: abc.Mapping[str, base.BaseEstimator | cv.Validated] | None,
        lags: abc.Sequence[int],
        calendar: bool,
        sample_weight: str | None,
        covariates: _class_lags.History,
    ) -> "Spec":
        """Validates configuration before fitting any classifiers."""
        if not isinstance(calendar, bool):
            raise ValueError("calendar must be boolean")
        if not isinstance(lags, abc.Sequence) or not lags:
            raise ValueError("Supply one or more lags")
        lengths = tuple(_validation.positive(lag, "lag") for lag in lags)
        if len(set(lengths)) != len(lengths):
            raise ValueError("Supply distinct lags")
        classifiers = _models(models)
        if sample_weight is not None:
            for name, estimator in classifiers.items():
                if not validation.has_fit_parameter(
                    cv.unwrap(estimator), "sample_weight"
                ):
                    raise ValueError(f"{name} must support sample_weight")
        return cls(
            metrics.vocabulary(classes),
            classifiers,
            lengths,
            calendar,
            sample_weight,
            covariates,
        )


@dataclasses.dataclass(frozen=True)
class Classifier:
    """One fitted estimator with its column order in the shared vocabulary."""

    active: np.ndarray
    estimator: base.BaseEstimator | None
    encoder: categories.Encoder
    report: dict[str, Any] | None = None

    def probabilities(self, current: np.ndarray, count: int) -> np.ndarray:
        """Returns aligned probabilities, leaving absent classes at zero."""
        output = np.zeros((len(current), count))
        matrix = self.encoder.matrix(current, self.estimator)
        if self.estimator is None:
            output[:, self.active] = 1
        else:
            with _processors.predicting(self.estimator, matrix.size):
                values = self.estimator.predict_proba(matrix)
            output[:, self.active] = metrics.probabilities(
                values, len(current), len(self.active)
            )
        return output


@dataclasses.dataclass(frozen=True)
class _Design:
    """Pooled training and live features for a single lead."""

    train: np.ndarray
    labels: np.ndarray
    current: np.ndarray
    weights: np.ndarray | None
    origins: np.ndarray
    released: np.ndarray
    previous_released: np.ndarray
    layout: categories.Layout

    def fit(self, estimator: base.BaseEstimator | cv.Validated) -> Classifier:
        """Aligns local class order with the fixed output columns."""
        train = np.ones(len(self.labels), dtype=bool)
        result = None
        report = None
        if isinstance(estimator, cv.Validated):
            result = cv.split(
                estimator,
                self.origins,
                self.released,
                self.labels,
                self.weights,
            )
            train = result.train
            report = result.report
        active, labels = np.unique(self.labels[train], return_inverse=True)
        encoder = self.layout.fit(self.train[train])
        if len(active) == 1:
            return Classifier(active, None, encoder, report)
        model = base.clone(cv.unwrap(estimator))
        options = {}
        if result is not None:
            options = cv.options(
                model,
                estimator,
                encoder.matrix(self.train[result.valid], model),
                np.searchsorted(active, self.labels[result.valid]),
                None if self.weights is None else self.weights[result.valid],
            )
        if self.weights is not None:
            options["sample_weight"] = self.weights[train]
        matrix = encoder.matrix(self.train[train], model)
        options.update(cv.categorical_options(model, matrix))
        with _processors.training(model, matrix.size):
            model.fit(matrix, labels, **options)
        codes = np.asarray(getattr(model, "classes_", None))
        if (
            codes.dtype.kind not in "iu"
            or not np.array_equal(
                np.sort(codes, axis=None), np.arange(len(active))
            )
            or codes.ndim != 1
        ):
            raise ValueError("Invalid classifier classes_ after fit")
        return Classifier(active[codes], model, encoder, report)


def _examples(
    panel: features.Panel,
    spec: Spec,
    ends: np.ndarray,
    origins: np.ndarray,
    lead: int,
    observed: np.ndarray,
    selection: horizon_features.Mask,
) -> np.ndarray:
    """One-hot encodes nominal lags and records the publication gap."""
    indices = ends[:, None] - np.asarray(spec.lags)
    labels = panel.targets[:, indices]
    indicators = labels[..., None] == np.arange(len(spec.classes))
    size = len(labels)
    lag_features = indicators.reshape(size, len(ends), -1)
    delays = np.broadcast_to(origins - ends, (size, len(ends)))
    known = panel.known[:, origins + lead - 1]
    if selection.excluded:
        known = np.delete(known, selection.excluded, axis=2)
    return np.concatenate(
        (lag_features, delays[..., None], known, observed[:, ends - 1]),
        axis=-1,
    )


def _designs(
    history: pd.DataFrame,
    future: pd.DataFrame,
    schema: _ragged.Schema,
    spec: Spec,
    horizon: int,
) -> abc.Iterator[_Design]:
    """Reconstructs publication cutoffs before forming each training example."""
    panel = features.aligned_panel(
        history[[*future.columns, "y"]], future, schema.freq, spec.calendar
    )
    size, count = panel.targets.shape
    minimum = max(*spec.lags, spec.covariates.minimum)
    if count < minimum + horizon:
        raise ValueError("Not enough history for lags and horizon")
    dates = history["ds"].to_numpy()[:count]
    releases = np.asarray(
        history.attrs.get("forecast_releases", history["ds"]),
        dtype="datetime64[ns]",
    ).reshape(size, count)
    # A gap in any series truncates all histories, matching Panel.window.
    prefix = np.maximum.accumulate(releases.max(axis=0))
    earlier = history.attrs.get("classification_prior_release")
    if earlier is not None:
        prefix = np.maximum(prefix, earlier.to_datetime64())
    published = np.searchsorted(prefix, dates, side="left")
    known_at = history.attrs.get("forecast_known_at")
    current = np.array([count + panel.horizon - horizon])
    times = None
    if known_at is not None:
        times = np.asarray(known_at, dtype="datetime64[ns]").reshape(
            size, count
        )
    observed = spec.covariates.observed(history, schema, size, count)
    weights = None
    if spec.sample_weight is not None:
        weights = history[spec.sample_weight].to_numpy().reshape(size, count)
    masks = horizon_features.masks(schema.known, schema.known_by_horizon)
    default = horizon_features.Mask((), bool(schema.known))
    for lead in range(1, horizon + 1):
        selection = masks.get(lead, default)
        origins = np.flatnonzero(published[: count - lead + 1] >= minimum)
        targets = origins + lead - 1
        mask = spec.covariates.eligible(
            times, published[origins], dates[origins], size
        )
        if selection.needs_release and times is not None:
            mask &= times[:, targets] < dates[origins]
        # Weights describe the training target. Zero weights must not introduce
        # extra classes, even for a classifier that inspects labels before fit.
        if weights is not None:
            mask &= weights[:, targets] > 0
        if not mask.any():
            raise ValueError(f"No eligible training examples at lead {lead}")
        train = _examples(
            panel, spec, published[origins], origins, lead, observed, selection
        )
        live = _examples(
            panel, spec, np.array([count]), current, lead, observed, selection
        )
        selected = tuple(
            key
            for i, key in enumerate(schema.known)
            if i not in selection.excluded
        )
        yield _Design(
            train[mask],
            panel.targets[:, targets][mask].astype(int),
            live[:, 0],
            None if weights is None else weights[:, targets][mask],
            np.broadcast_to(dates[origins], mask.shape)[mask],
            releases[:, targets][mask],
            releases[:, targets - 1][mask],
            spec.covariates.layout(
                len(spec.classes) * len(spec.lags) + 1,
                selected,
                observed.shape[-1],
            ),
        )


def forecast(
    history: pd.DataFrame,
    future: pd.DataFrame,
    schema: _ragged.Schema,
    spec: Spec,
    horizon: int,
) -> dict[str, np.ndarray]:
    """Fits one pooled classifier per lead and returns series-major matrices."""
    output = {name: [] for name in spec.models}
    for design in _designs(history, future, schema, spec, horizon):
        for name, estimator in spec.models.items():
            fitted = design.fit(estimator)
            output[name].append(
                fitted.probabilities(design.current, len(spec.classes))
            )
    return {
        name: np.stack(values, axis=1).reshape(-1, len(spec.classes))
        for name, values in output.items()
    }
