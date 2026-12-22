# SPDX-License-Identifier: SUL-1.0
"""Checks monitoring limits and alerts for missing or degraded outcomes."""

import dataclasses

import numpy as np
import pytest

from falak_ml import monitoring
from falak_ml import training
from tests import monitoring_data


@pytest.mark.parametrize(
    "options",
    [
        {"max_drift": -0.1},
        {"max_drift": 1.1},
        {"max_loss": np.nan},
        {"max_loss": 10**400},
        {"max_loss_increase": np.inf},
        {"min_samples": 0},
        {"min_samples": True},
        {"min_samples": 2.1},
    ],
)
def test_invalid_limits(options: dict[str, float]) -> None:
    """Reject thresholds that would silently disable an alert."""
    with pytest.raises(ValueError):
        monitoring.Thresholds(**options)


@pytest.mark.parametrize("bad", [-0.1, 1.01, np.nan, np.inf])
def test_invalid_predictions(bad: float) -> None:
    """Reject wrong prediction lengths and invalid probabilities."""
    baseline = monitoring.snapshot(monitoring_data.batch())
    with pytest.raises(ValueError, match="shape"):
        monitoring.compare(baseline, monitoring_data.batch(10), predictions=[0])
    with pytest.raises(ValueError, match="finite|probabilities"):
        monitoring.compare(
            baseline, monitoring_data.batch(10), predictions=[bad] * 4
        )


@pytest.mark.parametrize("loss, breach", [(0.4, False), (0.400001, True)])
def test_inclusive_increase_limit(loss: float, breach: bool) -> None:
    """A change from 0.3 to 0.4 should pass a 0.1 increase limit."""
    history = monitoring_data.batch(targets=(0,) * 4)
    rows = tuple(
        training.Prediction(0, index, time, 0, 0.3)
        for index, time in enumerate(history.decision_times)
    )
    result = training.Evaluation(rows, 1, "Mean absolute error", 0.3)
    baseline = monitoring.snapshot(
        history, task="regression", evaluation=result
    )
    current = monitoring_data.batch(10, targets=(0,) * 4)
    report = monitoring.compare(
        baseline,
        current,
        as_of=current.label_ends[-1],
        predictions=[loss] * 4,
        thresholds=monitoring.Thresholds(
            max_drift=1, max_loss_increase=0.1, min_samples=4
        ),
    )
    assert report.loss_increase == loss - 0.3
    assert ("loss_increase" in report.alerts) == breach


def test_resolved_degradation_alerts() -> None:
    """Detect outcome shifts, loss shifts and systematic underprediction."""
    history = monitoring_data.batch(targets=(0, 1, 0, 1))
    baseline = monitoring.snapshot(
        history, evaluation=monitoring_data.evaluation(history)
    )
    later = monitoring_data.batch(10, targets=(1, 1, 1, 1))
    limits = monitoring.Thresholds(
        max_drift=1,
        min_samples=2,
        max_target_drift=0.49,
        max_loss_drift=0.9,
        max_abs_bias=0.9,
    )
    report = monitoring.compare(
        baseline,
        later,
        predictions=[0] * 4,
        thresholds=limits,
        as_of=later.label_ends[-1],
    )
    assert report.alerts == ("target_drift", "loss_drift", "abs_bias")
    assert report.target_drift == 0.5
    assert report.loss_drift == 1
    assert report.bias == -1
    equal = dataclasses.replace(
        limits, max_target_drift=0.5, max_loss_drift=1, max_abs_bias=1
    )
    assert (
        monitoring.compare(
            baseline, later, predictions=[0] * 4, thresholds=equal
        ).status
        == "ok"
    )


def test_pending_outcomes_and_missing_predictions() -> None:
    """Ignore unresolved outcomes and report unavailable checks separately."""
    history = monitoring_data.batch(targets=(0, 1, 0, 1))
    baseline = monitoring.snapshot(
        history, evaluation=monitoring_data.evaluation(history)
    )
    later = monitoring_data.batch(10, targets=(0, 1, 0, np.nan))
    limits = monitoring.Thresholds(
        max_drift=1,
        min_samples=2,
        max_target_drift=0.2,
        max_loss_drift=0,
        max_abs_bias=0.1,
    )
    partial = monitoring.compare(baseline, later, thresholds=limits)
    assert partial.target_drift == pytest.approx(1 / 6)
    assert partial.insufficient == ("loss_drift", "abs_bias")
    assert partial.loss_drift is partial.bias is None
    complete = monitoring.compare(
        baseline, later, predictions=[0.25, 0.75, 0.25, 1], thresholds=limits
    )
    assert complete.status == "ok"
    assert complete.bias == pytest.approx(0.25 / 3)
    assert complete.loss_drift == 0
    short = monitoring.compare(
        baseline,
        later,
        predictions=[0.25, 0.75, 0.25, 1],
        thresholds=dataclasses.replace(limits, min_samples=4),
    )
    assert short.insufficient == (
        "prediction_drift",
        "target_drift",
        "loss_drift",
        "abs_bias",
    )


def test_regression_bias_roundoff() -> None:
    """A two-ULP rounding difference matters only for strict zero bounds."""
    baseline = monitoring.snapshot(monitoring_data.batch(), task="regression")
    later = monitoring_data.batch(10, targets=(0.3,) * 4)
    limits = monitoring.Thresholds(min_samples=2, max_abs_bias=0.1)
    report = monitoring.compare(
        baseline, later, predictions=[0.4] * 4, thresholds=limits
    )
    assert report.bias == pytest.approx(0.1)
    assert report.status == "ok"
    tiny = monitoring.compare(
        baseline,
        later,
        predictions=[np.nextafter(0.3, 1)] * 4,
        thresholds=dataclasses.replace(limits, max_abs_bias=0),
    )
    assert tiny.alerts == ("abs_bias",)


@pytest.mark.parametrize(
    "name, value",
    [
        ("max_target_drift", 1.01),
        ("max_loss_drift", 1.01),
        ("max_loss_drift", -1),
        ("max_abs_bias", np.inf),
        ("max_abs_bias", np.nan),
        ("max_target_drift", True),
    ],
)
def test_invalid_outcome_limits(name: str, value: float) -> None:
    """Each optional check validates its own limits."""
    with pytest.raises(ValueError):
        monitoring.Thresholds(**{name: value})


def test_invalid_outcome_definition() -> None:
    """Require the same outcome and a supported metric across periods."""
    history = monitoring_data.batch(targets=(0, 1, 0, 1))
    with pytest.raises(ValueError, match="binary or regression"):
        monitoring.snapshot(history, task="ranking")
    later = monitoring_data.batch(10, targets=(0, 1, 0, 1))
    with pytest.raises(ValueError, match="Target must match"):
        monitoring.compare(
            monitoring.snapshot(history),
            dataclasses.replace(later, target="quantity"),
        )


def test_missing_reference_distributions() -> None:
    """A feature-only reference cannot support historical loss comparisons."""
    baseline = monitoring.snapshot(monitoring_data.batch())
    with pytest.raises(ValueError, match="labeled reference"):
        monitoring.compare(
            baseline,
            monitoring_data.batch(10),
            thresholds=monitoring.Thresholds(max_target_drift=0),
        )
    with pytest.raises(ValueError, match="held-out evaluation"):
        monitoring.compare(
            baseline,
            monitoring_data.batch(10),
            thresholds=monitoring.Thresholds(max_loss_drift=0),
        )
