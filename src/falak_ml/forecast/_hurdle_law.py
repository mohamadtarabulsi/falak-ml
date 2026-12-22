# SPDX-License-Identifier: SUL-1.0
"""Fits and evaluates a two-part probability law for unit demand."""

import dataclasses

import numpy as np
from scipy import stats
from sklearn import base

from falak_ml.forecast import _count_forecasts
from falak_ml.forecast import _pooled
from falak_ml.forecast.count_regression import _Rate


def _probability(
    classifier: base.BaseEstimator, design: np.ndarray
) -> np.ndarray:
    """Finds the sale class without assuming the order of classifier output."""
    classes = np.asarray(classifier.classes_)
    values = np.asarray(classifier.predict_proba(design))
    if (
        classes.shape != (2,)
        or classes.dtype.kind not in "biuf"
        or not np.array_equal(np.sort(classes), [0, 1])
        or values.shape != (len(design), 2)
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
        or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("Expected sale probabilities for classes 0 and 1")
    ordered = values[:, np.argsort(classes)].astype(float)
    return ordered / ordered.sum(axis=1, keepdims=True)


@dataclasses.dataclass(frozen=True)
class Law:
    """Stores the sale probability and positive count law at each row."""

    mass: np.ndarray
    excess: np.ndarray
    dispersion: float

    @property
    def mean(self) -> np.ndarray:
        """Returns unconditional demand per forecast row."""
        return self.probability * (1 + self.excess)

    @property
    def probability(self) -> np.ndarray:
        """Returns the chance of a sale."""
        return self.mass[:, 1]

    def quantiles(self, levels: np.ndarray) -> np.ndarray:
        """Inverts the hurdle CDF including the probability mass at zero."""
        mass = self.probability[:, None]
        # Use P(0) directly to retain the boundary when 1 - P(1) rounds.
        active = levels > self.mass[:, :1]
        # Use survival probabilities so upper-tail levels cannot round to 1.
        tail = np.full(active.shape, 0.5)
        np.divide(1 - levels, mass, out=tail, where=active)
        tail = np.minimum(tail, np.nextafter(1.0, 0.0))
        mean = self.excess[:, None]
        if self.dispersion:
            values = stats.nbinom.isf(
                tail, 1 / self.dispersion, 1 / (1 + mean * self.dispersion)
            )
        else:
            values = stats.poisson.isf(tail, mean)
        return _count_forecasts.checked(np.where(active, values + 1, 0))

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """Draws positive sizes only for paths with a sale."""
        sold = rng.random(len(self.probability)) < self.probability
        mean = self.excess[sold]
        if self.dispersion:
            extra = rng.negative_binomial(
                1 / self.dispersion, 1 / (1 + mean * self.dispersion)
            )
        else:
            extra = rng.poisson(mean)
        result = np.zeros(len(sold), dtype=np.int64)
        result[sold] = 1 + extra
        return _count_forecasts.checked(result)


@dataclasses.dataclass(frozen=True)
class Fitted:
    """Predicts the chance of sale and the mean units beyond the first."""

    classifier: base.BaseEstimator | None
    rate: _Rate
    dispersion: float
    prevalence: float

    def predict(self, design: np.ndarray) -> Law:
        """Handles constant targets without fitting a one-class classifier."""
        if self.classifier is None:
            probability = np.broadcast_to(
                [1 - self.prevalence, self.prevalence], (len(design), 2)
            )
        else:
            probability = _probability(self.classifier, design)
        return Law(probability, self.rate.predict(design), self.dispersion)


def fit(
    rows: _pooled.Batch,
    occurrence: base.BaseEstimator,
    rate: _Rate,
    dispersion: float | None,
) -> Fitted:
    """Fits fresh clones to eligible labels and estimates overdispersion."""
    sold = rows.targets > 0
    classifier = None
    if sold.any() and not sold.all():
        classifier = base.clone(occurrence).fit(
            rows.design.copy(), sold.astype(int)
        )
    design = rows.design[sold]
    extra = rows.targets[sold] - 1
    fitted = base.clone(rate).fit(design.copy(), extra.copy())
    if dispersion is None:
        dispersion = 0.0
        if extra.any():
            mean = fitted.predict(design)
            denominator = mean @ mean
            if denominator > 0:
                numerator = np.sum((extra - mean) ** 2 - mean)
                dispersion = max(0.0, float(numerator) / float(denominator))
                if dispersion > 1e8:
                    raise ValueError("Estimated dispersion exceeds 1e8")
    # Near the Poisson limit p = 1 / (1 + dispersion * mean) loses precision.
    return Fitted(
        classifier,
        fitted,
        0.0 if dispersion < 1e-10 else dispersion,
        float(sold.mean()),
    )
