# SPDX-License-Identifier: SUL-1.0
"""Fits, saves and evaluates nominal forecasts with dependent sample paths."""

from collections import abc
import dataclasses
import os

import numpy as np
import pandas as pd
from sklearn import base

from falak_ml.forecast import _class_archive
from falak_ml.forecast import _class_chain as paths
from falak_ml.forecast import _class_lags
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _validation
from falak_ml.forecast import classifier_validation as cv
from falak_ml.forecast import objects
from falak_ml.forecast._class_fitting import _snapshots
from falak_ml.forecast.classification import _planned_features
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.regression_cv import _indexed_inputs, _Inputs

_Classes = abc.Sequence[str | int]
_Path = str | os.PathLike[str]


def _transitions(
    snapshot: paths.Snapshot,
    grid: pd.DataFrame,
    source: pd.DataFrame | None,
) -> list[np.ndarray]:
    """Checks target-date inputs against each head's original issue time."""
    horizon = len(snapshot.heads)
    plan = tuple((i, head.names) for i, head in enumerate(snapshot.heads, 1))
    known = tuple(dict.fromkeys(key for _, names in plan for key in names))
    rows = grid[["unique_id", "ds"]].copy()
    if known:
        if source is None:
            raise ValueError(
                "Supply future values and known_at for known inputs"
            )
        inputs = _Inputs(source, known, plan, None, horizon)
        levels = tuple(head.categories for head in snapshot.heads)
        _planned_features(inputs, rows, snapshot.dates[0], levels)
    return [
        head.transition(rows.iloc[i::horizon], len(snapshot.classes))
        for i, head in enumerate(snapshot.heads)
    ]


@dataclasses.dataclass(frozen=True, eq=False)
class FittedClassification:
    """A fixed-origin classifier for repeated evaluation of known scenarios."""

    _snapshot: paths.Snapshot

    @property
    def classes(self) -> tuple[str | int, ...]:
        """The vocabulary, including classes absent during fitting."""
        return self._snapshot.classes

    @property
    def origin(self) -> pd.Timestamp:
        """The first scored date and exclusive publication cutoff."""
        return self._snapshot.dates[0]

    @property
    def horizon(self) -> int:
        """Number of forecast periods after any reporting gap."""
        return len(self._snapshot.heads)

    def make_future_dataframe(self) -> pd.DataFrame:
        """Returns the forecast keys to join with planned covariates."""
        return self._snapshot.grid()[["unique_id", "ds"]]

    def _prepare(self, future: DataSource | None) -> tuple:
        """Computes transitions without reading future labels."""
        grid = self._snapshot.grid()
        source = None
        if future is not None:
            source = _indexed_inputs(read_data(future).reset_index(drop=True))
            if not any(head.names for head in self._snapshot.heads):
                raise ValueError("No future features were requested")
        return grid, _transitions(self._snapshot, grid, source)

    def validation_report(self) -> pd.DataFrame:
        """Reports validation dates, release cutoffs and weights by lead."""
        return cv.report(self._snapshot.heads)

    def predict_proba(
        self, *, future: DataSource | None = None
    ) -> pd.DataFrame:
        """Returns exact marginal class probabilities and most likely labels."""
        grid, transitions = self._prepare(future)
        return paths.marginal(self._snapshot, grid, transitions)

    def sample_paths(
        self,
        *,
        future: DataSource | None = None,
        num_samples: int = 500,
        seed: int = 0,
    ) -> pd.DataFrame:
        """Returns correlated draws keyed by unique_id, ds and sample."""
        num_samples = _validation.positive(num_samples, "num_samples")
        if (
            not isinstance(seed, (int, np.integer))
            or isinstance(seed, (bool, np.timedelta64))
            or seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer")
        grid, transitions = self._prepare(future)
        return paths.sample(
            self._snapshot, grid, transitions, num_samples, int(seed)
        )

    @objects.writes
    def save(self, path: _Path, *, data_only: bool = False) -> None:
        """Writes logistic parameters as JSON, or a custom classifier object."""
        with objects.fallback(self, path, data_only):
            _class_archive.save(self._snapshot, path)


@objects.reads
def load_classification(
    path: _Path, *, trusted: bool = False, sha256: str | None = None
) -> FittedClassification:
    """Restores a classifier written by FittedClassification.save."""
    if objects.stored(path):
        return objects.restored(path, FittedClassification, trusted)
    return FittedClassification(_class_archive.load(path))


def fit_classification(
    data: DataSource,
    *,
    classes: _Classes,
    horizon: int,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    known_by_horizon: horizon_features.Selection | None = None,
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    categorical_known: abc.Sequence[str] = (),
    categorical_past: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    lags: abc.Sequence[int] = (1, 2, 7),
    past_lags: _class_lags.LagMap | None = None,
    known_lags: _class_lags.LagMap | None = None,
    calendar: bool = True,
    max_history: int | None = None,
    chain: bool = True,
    inverse_penalty: float = 1.0,
    estimator: base.BaseEstimator | cv.Validated | None = None,
) -> FittedClassification:
    """Fits one pooled probability classifier per scored lead.

    Args:
        data: Regular panel with nominal y and optional available_at.
        classes: Ordered vocabulary of distinct text or integer labels.
        horizon: Number of scored dates, starting after the final target date.
        freq: Pandas calendar frequency.
        known: Numeric target-date inputs with a known_at timestamp.
        known_by_horizon: Scheduled inputs by scored lead, defaulting to all.
        static: Numeric constants per series.
        categorical: Fixed categorical attributes per series.
        categorical_known: Scheduled string or integer features with known_at.
        categorical_past: String or integer measurements from released rows.
        past: Numeric measurements released alongside each outcome.
        sample_weight: Column with nonnegative weights for training targets.
        lags: One-based offsets from the last published outcome.
        past_lags: One-based historical offsets per past column, default (1,).
        known_lags: Additional historical offsets per known column.
        calendar: Include target-date calendar features.
        max_history: Maximum published periods per series.
        chain: Condition each later head on the preceding scored outcome.
        inverse_penalty: Inverse strength of default logistic L2 regularization.
        estimator: Probability classifier or validated_classifier recipe. Cloned
            per lead without scaling. Custom fits stay in memory.

    Returns:
        A fixed-origin forecaster accepting new target-date scenarios.
    """
    snapshots = _snapshots(
        data,
        classes,
        horizon,
        freq,
        known,
        known_by_horizon,
        static,
        categorical,
        categorical_known,
        categorical_past,
        past,
        sample_weight,
        lags,
        past_lags,
        known_lags,
        calendar,
        max_history,
        chain,
        inverse_penalty,
        estimator,
        0,
        None,
    )
    return FittedClassification(next(snapshots)[0])


def backtest_class_paths(
    data: DataSource,
    *,
    classes: _Classes,
    horizon: int,
    windows: int,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    known_by_horizon: horizon_features.Selection | None = None,
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    categorical_known: abc.Sequence[str] = (),
    categorical_past: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    lags: abc.Sequence[int] = (1, 2, 7),
    past_lags: _class_lags.LagMap | None = None,
    known_lags: _class_lags.LagMap | None = None,
    calendar: bool = True,
    step: int | None = None,
    max_history: int | None = None,
    chain: bool = True,
    inverse_penalty: float = 1.0,
    estimator: base.BaseEstimator | cv.Validated | None = None,
) -> pd.DataFrame:
    """Refits at each historical origin, using fit_classification options.

    windows counts test origins, separated by step periods (default horizon).
    Sum conditional_log_loss within a series and origin for joint path loss,
    clipping each conditional probability below at 1e-15. Forecast columns
    are unconditional on held-out outcomes and support classification_scores.
    """
    snapshots = _snapshots(
        data,
        classes,
        horizon,
        freq,
        known,
        known_by_horizon,
        static,
        categorical,
        categorical_known,
        categorical_past,
        past,
        sample_weight,
        lags,
        past_lags,
        known_lags,
        calendar,
        max_history,
        chain,
        inverse_penalty,
        estimator,
        _validation.positive(windows, "windows"),
        step,
    )
    results = []
    for snapshot, source, frame in snapshots:
        grid = snapshot.grid()
        transitions = _transitions(snapshot, grid, source)
        predicted = paths.marginal(snapshot, grid, transitions)
        truth = frame[["unique_id", "ds", "y", "available_at"]]
        results.append(paths.evaluate(snapshot, predicted, transitions, truth))
    return pd.concat(results, ignore_index=True)
