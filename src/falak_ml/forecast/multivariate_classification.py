# SPDX-License-Identifier: SUL-1.0
"""Forecasts related nominal outcomes with a separate vocabulary per target."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _class_lags
from falak_ml.forecast import _ragged
from falak_ml.forecast import classification_metrics as metrics
from falak_ml.forecast import fitted_classification as single
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _timestamps

_Classes = abc.Mapping[str, abc.Sequence[str | int]]
_Lags = abc.Sequence[int] | _class_lags.LagMap
_Releases = abc.Mapping[str, str] | None
_KEYS = {"ds", "unique_id", "available_at", "known_at"}
_ROLES = (
    "known",
    "past",
    "static",
    "categorical",
    "categorical_known",
    "categorical_past",
)


@dataclasses.dataclass(frozen=True)
class FittedMultivariateClassification:
    """A collection of conditional classifiers with a shared information set."""

    _models: tuple[tuple[str, single.FittedClassification], ...]

    @property
    def models(self) -> dict[str, single.FittedClassification]:
        """Returns classifiers for inspection or saving logistic fits."""
        return dict(self._models)

    @property
    def classes(self) -> dict[str, tuple[str | int, ...]]:
        """Returns the fixed vocabulary for each component."""
        return {name: model.classes for name, model in self._models}

    @property
    def horizon(self) -> int:
        """Returns the number of scored periods."""
        return self._models[0][1].horizon

    @property
    def origin(self) -> pd.Timestamp:
        """Returns the first forecast date and exclusive release cutoff."""
        return self._models[0][1].origin

    def make_future_dataframe(self) -> pd.DataFrame:
        """Returns a single grid of keys for attaching future plans."""
        return self._models[0][1].make_future_dataframe()

    def validation_report(self) -> pd.DataFrame:
        """Reports chronological validation audits by component and lead."""
        frames = []
        for name, model in self._models:
            report = model.validation_report()
            if not report.empty:
                frames.append(report.assign(component=name))
        return (
            pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        )

    def predict_proba(
        self, *, future: DataSource | None = None
    ) -> dict[str, pd.DataFrame]:
        """Returns a separate marginal probability table per component."""
        plans = None if future is None else read_data(future)
        return {
            name: model.predict_proba(future=plans)
            for name, model in self._models
        }

    def sample_paths(
        self,
        *,
        future: DataSource | None = None,
        num_samples: int = 500,
        seed: int = 0,
    ) -> dict[str, pd.DataFrame]:
        """Samples paths independently by component given the inputs."""
        if (
            not isinstance(seed, (int, np.integer))
            or isinstance(seed, (bool, np.timedelta64))
            or seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer")
        plans = None if future is None else read_data(future)
        streams = np.random.SeedSequence(int(seed)).spawn(len(self._models))
        return {
            name: model.sample_paths(
                future=plans,
                num_samples=num_samples,
                seed=int(stream.generate_state(1, dtype=np.uint64)[0]),
            )
            for (name, model), stream in zip(self._models, streams, strict=True)
        }


def _clocks(
    frame: pd.DataFrame, observed: np.ndarray, releases: abc.Mapping
) -> None:
    """Uses the last publication time in each observed vector."""
    dates = _timestamps(frame.loc[observed, "ds"])
    latest = dates
    names = set(releases.values())
    if "available_at" in frame:
        names.add("available_at")
    for name in names:
        release = _timestamps(frame.loc[observed, name])
        if (release < dates).any():
            raise ValueError(f"{name} cannot precede ds")
        latest = latest.where(latest >= release, release)
    frame["available_at"] = latest


def _valid_target(name: Any, frame: pd.DataFrame) -> bool:
    return (
        isinstance(name, str)
        and bool(name)
        and name.isprintable()
        and name.strip() == name
        and name in frame
        and name not in _KEYS
    )


def _separate(names: abc.Iterable, frame: pd.DataFrame, reserved: set) -> bool:
    """Find every name among the columns that have no other role."""
    return all(
        isinstance(name, str) and name in frame and name not in reserved
        for name in names
    )


def _features(options: dict) -> list:
    """List the columns that the options turn into model inputs or weights."""
    names = [
        name for role in _ROLES for name in _ragged.names(options.get(role, ()))
    ]
    if options.get("sample_weight") is not None:
        names.append(options["sample_weight"])
    return names


def _validate(
    frame: pd.DataFrame, classes: _Classes, releases: _Releases, options: dict
) -> tuple[str, ...]:
    """Prevents target and publication columns from entering other roles."""
    if (
        not isinstance(classes, abc.Mapping)
        or len(classes) < 2
        or not all(_valid_target(name, frame) for name in classes)
        or "ds" not in frame
        or "y" in frame
        and "y" not in classes
    ):
        raise ValueError("Declare at least two target columns in classes")
    reserved = set(classes) | _KEYS
    if releases is not None:
        if (
            not isinstance(releases, abc.Mapping)
            or set(releases) != set(classes)
            or not _separate(releases.values(), frame, reserved)
        ):
            raise ValueError("Map each target to a release column in releases")
        reserved.update(releases.values())
    if not _separate(_features(options), frame, reserved):
        raise ValueError(
            "Supply feature columns distinct from all targets and clocks"
        )
    return tuple(sorted(classes))


def _by_target(value, names: tuple[str, ...], option: str) -> dict:
    """Broadcasts a shared setting or validates a complete mapping."""
    if not isinstance(value, abc.Mapping):
        return dict.fromkeys(names, value)
    if set(value) != set(names):
        raise ValueError(f"Map every target in {option}")
    return dict(value)


def _components(data, classes, lags, releases, options) -> abc.Iterator[tuple]:
    """Builds one-hot cross-lags using only the declared vocabulary."""
    frame = read_data(data).copy().reset_index(drop=True)
    names = _validate(frame, classes, releases, options)
    past = _ragged.names(options.get("past", ()))
    all_past = past + _ragged.names(options.get("categorical_past", ()))
    _class_lags.History.make(all_past, (), options.get("past_lags"), None)
    offsets = _by_target(lags, names, "lags")
    estimators = _by_target(options.get("estimator"), names, "estimator")
    vocabulary = {key: metrics.vocabulary(classes[key]) for key in names}
    codes = {
        key: metrics.encode(frame[key], vocabulary[key], future=True)
        for key in names
    }
    observed = np.isfinite(codes[names[0]])
    if any(
        not np.array_equal(np.isfinite(row), observed) for row in codes.values()
    ):
        raise ValueError("All targets must share the same observed rows")
    if releases is not None:
        _clocks(frame, observed, releases)

    prefix = "_class_lag_"
    while any(str(key).startswith(prefix) for key in frame):
        prefix += "_"
    indicators = {}
    for i, key in enumerate(names):
        for j in range(len(vocabulary[key])):
            values = (codes[key] == j).astype(float)
            values[~observed] = np.nan
            indicators[f"{prefix}{i}_{j}"] = (key, values)

    common = frame.drop(columns=list(names))
    for name in names:
        columns = {}
        history = dict(options.get("past_lags") or {})
        for feature, (key, values) in indicators.items():
            if key != name:
                columns[feature] = values
                history[feature] = offsets[key]
        design = pd.concat(
            [common.assign(y=frame[name]), pd.DataFrame(columns)], axis=1
        )
        yield name, design, dict(
            options,
            classes=vocabulary[name],
            lags=offsets[name],
            estimator=estimators[name],
            past=past + tuple(columns),
            past_lags=history,
        )


def fit_multivariate_classification(
    data: DataSource,
    *,
    classes: _Classes,
    horizon: int,
    lags: _Lags = (1, 2, 7),
    releases: _Releases = None,
    **options: Any,
) -> FittedMultivariateClassification:
    """Fits conditional classifiers to a panel of jointly released vectors.

    Args:
        data: Regular wide panel with one column per categorical target.
        classes: Fixed label sequences indexed by target column name.
        horizon: Number of periods to forecast after any reporting gap.
        lags: One-based offsets into the released history, shared or mapped
            by source target. Each classifier sees lags of all targets.
        releases: Optional per-target publication column names. A row becomes
            visible after all releases, including any shared available_at.
        **options: Other fit_classification settings. The estimator may also
            be a mapping with one entry per target.

    Returns:
        A fitted collection with one probability table per target.
    """
    return FittedMultivariateClassification(
        tuple(
            (name, single.fit_classification(frame, horizon=horizon, **args))
            for name, frame, args in _components(
                data, classes, lags, releases, options
            )
        )
    )


def backtest_multivariate_classification(
    data: DataSource,
    *,
    classes: _Classes,
    horizon: int,
    windows: int,
    step: int | None = None,
    lags: _Lags = (1, 2, 7),
    releases: _Releases = None,
    **options: Any,
) -> dict[str, pd.DataFrame]:
    """Refits at each origin and returns backtest_class_paths tables by target.

    Inputs match fit_multivariate_classification. The windows and step settings
    select a common schedule for all targets, using nonoverlapping windows by
    default. Score each table with classification_scores.
    """
    return {
        name: single.backtest_class_paths(
            frame, horizon=horizon, windows=windows, step=step, **args
        )
        for name, frame, args in _components(
            data, classes, lags, releases, options
        )
    }
