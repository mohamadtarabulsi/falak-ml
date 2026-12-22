# SPDX-License-Identifier: SUL-1.0
"""Forecasts a fixed set of legal combinations of categorical outcomes."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import classification_metrics as metrics
from falak_ml.forecast import fitted_classification as single
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.multivariate_classification import (
    _clocks,
    _validate,
)

_States = abc.Mapping[str | int, abc.Mapping[str, str | int]]


@dataclasses.dataclass(frozen=True)
class _Domain:
    """Stores one immutable row per state and a vocabulary for each axis."""

    labels: tuple
    columns: tuple[tuple[str, tuple, tuple], ...]

    @classmethod
    def make(cls, states: _States):
        """Requires a small, fixed set of distinct and complete vectors."""
        if not isinstance(states, abc.Mapping) or not 2 <= len(states) <= 64:
            raise ValueError("Map 2 to 64 joint states to target values")
        labels = metrics.names(tuple(states))
        rows = tuple(states.values())
        if not all(isinstance(row, abc.Mapping) for row in rows):
            raise ValueError("Each state must map target names to values")
        keys = tuple(rows[0])
        if (
            len(keys) < 2
            or "joint" in keys
            or any(set(row) != set(keys) for row in rows)
        ):
            raise ValueError(
                "Use the same two or more targets per state, excluding joint"
            )
        columns = []
        for key in keys:
            values = tuple(metrics.names((row[key],))[0] for row in rows)
            vocab = metrics.vocabulary(tuple(dict.fromkeys(values)))
            columns.append((key, values, vocab))
        if len({tuple(row[k] for k in keys) for row in rows}) < len(rows):
            raise ValueError("Two states represent the same combination")
        return cls(labels, tuple(columns))

    @property
    def classes(self) -> dict[str, tuple[str | int, ...]]:
        """Returns the vocabulary per target in declaration order."""
        return {key: vocab for key, _, vocab in self.columns}

    def encode(
        self,
        data: DataSource,
        releases: abc.Mapping[str, str] | None,
        options: dict,
    ) -> pd.DataFrame:
        """Encodes observed vectors and waits for the last component release."""
        if "classes" in options:
            raise ValueError("Specify the class labels through states")
        frame = read_data(data).copy().reset_index(drop=True)
        names = _validate(frame, self.classes, releases, options)
        codes = np.column_stack(
            [
                metrics.encode(frame[key], vocab, future=True)
                for key, _, vocab in self.columns
            ]
        )
        observed = np.isfinite(codes[:, 0])
        if np.any(np.isfinite(codes) != observed[:, None]):
            raise ValueError("All targets must share the same observed rows")
        if releases is not None:
            _clocks(frame, observed, releases)
        lookup = {
            tuple(
                vocab.index(values[i]) for _, values, vocab in self.columns
            ): label
            for i, label in enumerate(self.labels)
        }
        target = np.full(len(frame), np.nan, dtype=object)
        try:
            target[observed] = [lookup[tuple(row)] for row in codes[observed]]
        except KeyError as error:
            raise ValueError(
                "Observed combination missing from states"
            ) from error
        return frame.drop(columns=list(names)).assign(y=target)

    def components(
        self, table: pd.DataFrame, *, draws: bool = False
    ) -> dict[str, pd.DataFrame]:
        """Projects paths or sums joint probabilities along each axis."""
        probabilities = [f"prob_{label}" for label in self.labels]
        table = table.drop(columns=["conditional_log_loss"], errors="ignore")
        base = table if draws else table.drop(columns=probabilities)
        indices = {
            key: metrics.encode(base[key], self.labels)
            for key in ("actual", "prediction", "reference")
            if key in base
        }
        result = {}
        for key, values, vocab in self.columns:
            component = base.copy()
            labels = np.asarray(values, dtype=object)
            for name, codes in indices.items():
                component[name] = labels[codes]
            if not draws:
                indicator = np.eye(len(vocab))[[vocab.index(v) for v in values]]
                marginal = table[probabilities].to_numpy() @ indicator
                component["prediction"] = np.asarray(vocab, dtype=object)[
                    marginal.argmax(axis=1)
                ]
                component[[f"prob_{label}" for label in vocab]] = marginal
            result[key] = component
        return result


@dataclasses.dataclass(frozen=True)
class FittedJointClassification:
    """One classifier over legal states shared by all target components."""

    joint: single.FittedClassification
    _domain: _Domain

    @property
    def classes(self) -> dict[str, tuple[str | int, ...]]:
        """Returns the labels per component in first-declared order."""
        return self._domain.classes

    @property
    def origin(self) -> pd.Timestamp:
        """Returns the forecast origin and exclusive release cutoff."""
        return self.joint.origin

    @property
    def horizon(self) -> int:
        """Returns the number of scored periods after any reporting gap."""
        return self.joint.horizon

    def validation_report(self) -> pd.DataFrame:
        """Reports chronological validation dates and weights per lead."""
        return self.joint.validation_report()

    def make_future_dataframe(self) -> pd.DataFrame:
        """Returns future keys for attaching known plans."""
        return self.joint.make_future_dataframe()

    def predict_proba(
        self, *, future: DataSource | None = None
    ) -> pd.DataFrame:
        """Returns the probabilities of each legal state and the joint mode."""
        return self.joint.predict_proba(future=future)

    def predict_marginals(
        self, *, future: DataSource | None = None
    ) -> dict[str, pd.DataFrame]:
        """Returns exact component probabilities and their individual modes."""
        return self._domain.components(self.predict_proba(future=future))

    def sample_paths(
        self,
        *,
        future: DataSource | None = None,
        num_samples: int = 500,
        seed: int = 0,
    ) -> dict[str, pd.DataFrame]:
        """Returns aligned components from a single set of joint draws."""
        draws = self.joint.sample_paths(
            future=future, num_samples=num_samples, seed=seed
        )
        return self._domain.components(draws, draws=True)


def fit_joint_classification(
    data: DataSource,
    *,
    states: _States,
    horizon: int,
    releases: abc.Mapping[str, str] | None = None,
    **options: Any,
) -> FittedJointClassification:
    """Learns conditional probabilities over legal combinations.

    Args:
        data: Wide training panel with one column per target.
        states: Map from 2 to 64 state labels to target and label mappings.
            Supply the domain before looking at evaluation data.
        horizon: Number of scored periods.
        releases: Optional mapping from each target to its publication clock.
        **options: Additional fit_classification settings shared by all states.

    Returns:
        A joint model with exact component marginals and linked draws.
    """
    domain = _Domain.make(states)
    frame = domain.encode(data, releases, options)
    model = single.fit_classification(
        frame, classes=domain.labels, horizon=horizon, **options
    )
    return FittedJointClassification(model, domain)


def backtest_joint_classification(
    data: DataSource,
    *,
    states: _States,
    horizon: int,
    windows: int,
    releases: abc.Mapping[str, str] | None = None,
    **options: Any,
) -> dict[str, pd.DataFrame]:
    """Refits at successive origins with a fixed state domain.

    Uses fit_joint_classification inputs plus the backtest_class_paths
    windows and optional step settings. The joint table contains joint
    predictions and conditional path losses. Each target table contains
    observed labels and unconditional marginal forecasts for scoring.
    """
    domain = _Domain.make(states)
    frame = domain.encode(data, releases, options)
    table = single.backtest_class_paths(
        frame,
        classes=domain.labels,
        horizon=horizon,
        windows=windows,
        **options,
    )
    return {"joint": table, **domain.components(table)}
