# SPDX-License-Identifier: SUL-1.0
"""Regressions for distribution changes, invalid data and outcome cutoffs."""

import dataclasses
import datetime
import zoneinfo

import numpy as np
from numpy import typing as npt
import pytest

from falak_ml import dataset
from falak_ml import monitoring

_NOW = datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC)
_DAY = datetime.timedelta(days=1)
_LIMITS = monitoring.Thresholds(min_samples=1)


def _batch(
    values: npt.ArrayLike,
    *,
    when: datetime.datetime = _NOW,
    targets: npt.ArrayLike | None = None,
) -> dataset.Dataset:
    """Creates a single decision cohort with optional same-day labels."""
    matrix = np.asanyarray(values).reshape(-1, 1)
    times = (when,) * len(matrix)
    return dataset.Dataset(
        decision_times=times,
        available_at=(when - _DAY,) * len(matrix),
        label_ends=() if targets is None else times,
        features=("sensor",),
        target=None if targets is None else "response",
        x=matrix,
        y=None if targets is None else np.asanyarray(targets),
    )


def test_rare_middle_category() -> None:
    """An uncommon level can sit between two sampled ranks."""
    past = np.repeat((0.0, 1.0, 2.0), (1001, 1, 999))
    baseline = monitoring.snapshot(_batch(past))
    assert baseline.distributions[0].knots == (0, 1, 2)
    current = past.copy()
    current[1001] = 1.5
    result = monitoring.compare(
        baseline,
        _batch(current, when=_NOW + _DAY),
        thresholds=monitoring.Thresholds(max_drift=0),
    )
    assert result.feature_drift == (("sensor", 1 / len(past)),)
    assert result.alerts == ("feature:sensor",)


def test_constant_batch_against_variable_reference() -> None:
    """A stuck sensor at the historical median changes both tails."""
    baseline = monitoring.snapshot(_batch([-1, -1, 0, 1, 1]))
    result = monitoring.compare(
        baseline, _batch([0] * 5, when=_NOW + _DAY), thresholds=_LIMITS
    )
    assert result.feature_drift == (("sensor", 0.4),)
    assert result.alerts == ("feature:sensor",)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_distinct_integers_cannot_collapse_to_one_value(
    dtype: type[np.integer],
) -> None:
    """Converting an inexact integer to float can conceal an entire shift."""
    original = np.array([2**53], dtype=dtype)
    baseline = monitoring.snapshot(_batch(original))
    moved = original + 1
    with pytest.raises(ValueError, match="precision"):
        monitoring.compare(baseline, _batch(moved, when=_NOW + _DAY))
    with pytest.raises(ValueError, match="precision"):
        monitoring.snapshot(_batch(moved))


def test_masked_features_and_predictions() -> None:
    """A missing reading can have a plausible numeric value under its mask."""
    masked = np.ma.array([0, 1], mask=[True, False])
    with pytest.raises(ValueError, match="Masked"):
        monitoring.snapshot(_batch(masked))
    baseline = monitoring.snapshot(_batch([0, 1]))
    with pytest.raises(ValueError, match="Masked"):
        monitoring.compare(baseline, _batch(masked, when=_NOW + _DAY))
    with pytest.raises(ValueError, match="Masked"):
        monitoring.compare(
            baseline, _batch([0, 1], when=_NOW + _DAY), predictions=masked
        )


def test_masked_outcome_only_matters_after_resolution() -> None:
    """Do not count the hidden value, even if it matches the prediction."""
    baseline = monitoring.snapshot(_batch([0, 1]))
    targets = np.ma.array([0, 1], mask=[True, False])
    current = _batch([0, 1], when=_NOW + _DAY, targets=targets)
    later = _NOW + 2 * _DAY
    current = dataclasses.replace(current, label_ends=(later, _NOW + _DAY))
    early = monitoring.compare(baseline, current, predictions=[0, 0])
    assert early.loss == 1
    assert early.resolved == early.pending == 1
    with pytest.raises(ValueError, match="Masked"):
        monitoring.compare(baseline, current, predictions=[0, 0], as_of=later)
    with pytest.raises(ValueError, match="Masked"):
        monitoring.snapshot(current)


def test_resolution_in_repeated_hour() -> None:
    """Local 01:05 on the second pass follows 01:55 on the first."""
    zone = zoneinfo.ZoneInfo("America/New_York")
    first = datetime.datetime(2025, 11, 2, 1, 55, tzinfo=zone)
    second = first.replace(minute=5, fold=1)
    baseline = monitoring.snapshot(_batch([1]))
    data = _batch([1], when=first, targets=[1])
    data = dataclasses.replace(data, label_ends=(second,))
    early = monitoring.compare(baseline, data, predictions=[0])
    assert early.pending == 1
    assert early.loss is None
    final = monitoring.compare(baseline, data, predictions=[0], as_of=second)
    assert final.resolved == 1
    assert final.loss == 1
    with pytest.raises(ValueError, match="after as_of"):
        monitoring.compare(baseline, _batch([1], when=second), as_of=first)


@pytest.mark.parametrize(
    "task, target, prediction, limit",
    [("binary", 0, 0.2, 0.04), ("regression", 0.3, 0.4, 0.1)],
)
def test_inclusive_loss_limit(
    task: str, target: float, prediction: float, limit: float
) -> None:
    """Rounding in a squared or absolute error should not cause an alert."""
    baseline = monitoring.snapshot(_batch([1]), task=task)
    data = _batch([1], when=_NOW + _DAY, targets=[target])
    limits = dataclasses.replace(_LIMITS, max_loss=limit)
    result = monitoring.compare(
        baseline, data, predictions=[prediction], thresholds=limits
    )
    assert result.loss == pytest.approx(limit)
    assert result.status == "ok"
    breach = monitoring.compare(
        baseline, data, predictions=[prediction + 1e-12], thresholds=limits
    )
    assert breach.alerts == ("loss",)


def test_zero_loss_limit() -> None:
    """A zero absolute loss limit still detects a subnormal error."""
    baseline = monitoring.snapshot(_batch([1]), task="regression")
    data = _batch([1], when=_NOW + _DAY, targets=[0])
    limits = dataclasses.replace(_LIMITS, max_loss=0)
    result = monitoring.compare(
        baseline, data, predictions=[5e-324], thresholds=limits
    )
    assert result.alerts == ("loss",)


@pytest.mark.parametrize("name", [1, "sensor ", " ", "sensor\nvalue"])
def test_ambiguous_column_names(name: object) -> None:
    """Feature and target names must be safe, distinct JSON strings."""
    data = _batch([0], targets=[1])
    for updated in (
        dataclasses.replace(data, features=(name,)),
        dataclasses.replace(data, target=name),
    ):
        with pytest.raises(ValueError, match="Column names"):
            monitoring.snapshot(updated)
