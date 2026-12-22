# SPDX-License-Identifier: SUL-1.0
"""Checks drift summaries, independent limits and the label time boundary."""

import dataclasses
import datetime
import json
import pathlib

import numpy as np
import pytest
from scipy import stats

from falak_ml import dataset
from falak_ml import monitoring
from falak_ml import schema
from falak_ml import training
from tests import monitoring_data

_LIMITS = monitoring.Thresholds(min_samples=4)


@pytest.mark.parametrize("direction", [-1, 1])
def test_ties_and_constant_reference(direction: int) -> None:
    """Moving mass to either side of a constant must change the estimate."""
    history = monitoring_data.batch(values=(0, 0, 0, 0))
    baseline = monitoring.snapshot(history)
    history.x.fill(42)
    current = monitoring_data.batch(10, (0, 0, 0, direction))
    report = monitoring.compare(baseline, current, thresholds=_LIMITS)
    assert report.status == "alert"
    assert report.alerts == ("feature:signal",)
    assert report.feature_drift == (("signal", 0.25),)
    limits = dataclasses.replace(_LIMITS, max_drift=0.25)
    assert (
        monitoring.compare(baseline, current, thresholds=limits).status == "ok"
    )


@pytest.mark.parametrize("count", [1, 37, 101, 1093])
def test_summary_bounds(count: int) -> None:
    """Compare the sampled CDF gap with an independent full-sample statistic."""
    rng = np.random.default_rng(82)
    old = rng.normal(size=count).round(2)
    new = rng.normal(loc=0.5, size=249).round(2)
    baseline = monitoring.snapshot(monitoring_data.batch(values=tuple(old)))
    result = monitoring.compare(
        baseline, monitoring_data.batch(count, tuple(new))
    )
    gap = result.feature_drift[0][1]
    expected = stats.ks_2samp(old, new).statistic
    assert len(baseline.distributions[0].knots) <= 101
    assert expected - (0 if count <= 101 else 0.01) - 1e-12 <= gap
    assert gap <= expected + 1e-12


def test_limits_apply_only_to_sufficient_samples() -> None:
    """Distinguish insufficient references, missing loss and real alerts."""
    baseline = monitoring.snapshot(monitoring_data.batch())
    limits = dataclasses.replace(_LIMITS, max_loss=0.1)
    for count in (3, 4):
        report = monitoring.compare(
            baseline,
            monitoring_data.batch(10, (10,) * count),
            thresholds=limits,
        )
        assert report.loss is None
        assert report.pending == report.resolved == 0
        if count < limits.min_samples:
            assert report.status == "insufficient_data"
            assert not report.alerts
            assert report.insufficient == ("feature:signal", "loss")
        else:
            assert report.status == "alert"
            assert report.alerts == ("feature:signal",)
            assert report.insufficient == ("loss",)
    small = monitoring.snapshot(monitoring_data.batch(values=(1,)))
    assert (
        monitoring.compare(
            small, monitoring_data.batch(10), thresholds=_LIMITS
        ).status
        == "insufficient_data"
    )


def test_only_resolved_rows_contribute() -> None:
    """The earliest row resolves last and can change without affecting loss."""
    history = monitoring_data.batch(targets=(0, 0, 0, 1))
    baseline = monitoring.snapshot(
        history, evaluation=monitoring_data.evaluation(history)
    )
    data = monitoring_data.batch(10, targets=(1, 0, 1, 0))
    ends = (
        monitoring_data.START + 16 * monitoring_data.DAY,
    ) + data.label_ends[1:]
    data = dataclasses.replace(data, label_ends=ends)
    limits = monitoring.Thresholds(
        min_samples=2, max_loss=0.49, max_loss_increase=0.4
    )
    report = monitoring.compare(
        baseline, data, predictions=[1, 0, 0, 1], thresholds=limits
    )
    assert report.resolved == report.pending == 2
    assert report.metric == "Brier score"
    assert report.reference_loss == 0.0625
    assert report.loss == 0.5
    assert report.loss_increase == 0.4375
    assert report.prediction_drift == 0.5
    assert report.alerts == ("prediction_drift", "loss", "loss_increase")
    data.y[[0, 3]] = np.nan
    assert (
        monitoring.compare(
            baseline, data, predictions=[1, 0, 0, 1], thresholds=limits
        )
        == report
    )
    later = monitoring_data.START + monitoring_data.DAY * 17
    with pytest.raises(ValueError, match="finite"):
        monitoring.compare(
            baseline, data, predictions=[1, 0, 0, 1], as_of=later
        )


def test_absolute_limit_and_increase_have_different_denominators() -> None:
    """Only a change in loss needs enough held-out reference predictions."""
    history = monitoring_data.batch(targets=(0, 1, 0, 1))
    baseline = monitoring.snapshot(
        history, evaluation=monitoring_data.evaluation(history)
    )
    current = monitoring_data.batch(10, targets=(1, 1, 1, 1))
    report = monitoring.compare(
        baseline,
        current,
        as_of=current.label_ends[-1],
        predictions=[0] * 4,
        thresholds=dataclasses.replace(
            _LIMITS, max_loss=0.1, max_loss_increase=0
        ),
    )
    assert report.loss == 1
    assert report.alerts == ("loss",)
    assert report.insufficient == ("prediction_drift", "loss_increase")
    assert report.reference_predictions == 2
    assert report.resolved == 4
    assert report.pending == 0
    assert (
        json.loads(json.dumps(report.to_dict(), allow_nan=False))
        == report.to_dict()
    )


def test_regression_and_utc_cutoff() -> None:
    """Mean absolute errors use all labels resolved at the same UTC instant."""
    baseline = monitoring.snapshot(monitoring_data.batch(), task="regression")
    current = monitoring_data.batch(10, targets=(4, -2, 3, -2))
    cutoff = current.label_ends[-1].astimezone(
        datetime.timezone(datetime.timedelta(hours=-7))
    )
    report = monitoring.compare(
        baseline,
        current,
        as_of=cutoff,
        predictions=[1, 1, 5, -2],
        thresholds=dataclasses.replace(_LIMITS, max_loss=2),
    )
    assert report.as_of.tzinfo is datetime.UTC
    assert report.metric == "Mean absolute error"
    assert report.loss == 2
    assert report.loss_increase is None
    assert report.status == "ok"
    with pytest.raises(ValueError, match="held-out"):
        monitoring.compare(
            baseline,
            current,
            thresholds=dataclasses.replace(_LIMITS, max_loss_increase=1),
        )


def test_extreme_regression_loss() -> None:
    """Distinguish overflow of a sum from an unrepresentable single error."""
    baseline = monitoring.snapshot(monitoring_data.batch(), task="regression")
    current = monitoring_data.batch(10, targets=(1e308, 1e308, 1e308, 1e308))
    report = monitoring.compare(baseline, current, predictions=[0] * 4)
    assert report.loss == 1e308
    with pytest.raises(ValueError, match="Nonfinite"):
        monitoring.compare(baseline, current, predictions=[-1e308] * 4)


def test_time_boundaries() -> None:
    """An early reference row can rule out the entire later batch."""
    data = monitoring_data.batch(targets=(0, 1, 0, 1))
    current = monitoring_data.batch(10)
    ends = (current.decision_times[0],) + data.label_ends[1:]
    late = monitoring.snapshot(dataclasses.replace(data, label_ends=ends))
    with pytest.raises(ValueError, match="strictly after"):
        monitoring.compare(late, current)
    baseline = monitoring.snapshot(data)
    with pytest.raises(ValueError, match="after as_of"):
        monitoring.compare(baseline, current, as_of=current.decision_times[0])
    with pytest.raises(ValueError, match="timezone"):
        monitoring.compare(
            baseline, current, as_of=datetime.datetime(2026, 1, 1)
        )
    unavailable = dataclasses.replace(
        current, available_at=current.decision_times
    )
    with pytest.raises(ValueError, match="unavailable"):
        monitoring.compare(baseline, unavailable)


def test_validate_resolved_targets_without_predictions() -> None:
    """Invalid labels matter only once their outcomes are known."""
    baseline = monitoring.snapshot(monitoring_data.batch())
    current = monitoring_data.batch(10, targets=(1, 0, 1, 2))
    report = monitoring.compare(baseline, current)
    assert report.resolved == 3
    assert report.loss is None
    with pytest.raises(ValueError, match="Binary"):
        monitoring.compare(baseline, current, as_of=current.label_ends[-1])


def test_schema_and_domain() -> None:
    """A matching feature name alone cannot identify a revised input."""
    data = monitoring_data.batch()
    feature = schema.Feature("signal", "sensor", "v1", "kg", minimum=0)
    spec = schema.FeatureSchema((feature,))
    batch = dataclasses.replace(
        data, schema=spec, feature_times=tuple((t,) for t in data.available_at)
    )
    baseline = monitoring.snapshot(batch)
    assert baseline.schema == spec
    current = monitoring_data.batch(10)
    with pytest.raises(ValueError, match="schema"):
        monitoring.compare(baseline, current)
    revised = dataclasses.replace(feature, version="v2")
    current = dataclasses.replace(
        current,
        schema=schema.FeatureSchema((revised,)),
        feature_times=tuple((t,) for t in current.available_at),
    )
    with pytest.raises(ValueError, match="schema"):
        monitoring.compare(baseline, current)
    current.x[0, 0] = -1
    with pytest.raises(ValueError, match="below minimum"):
        monitoring.compare(baseline, dataclasses.replace(current, schema=spec))


def test_evaluation_alignment() -> None:
    """An evaluation from another task, row order or label set is invalid."""
    data = monitoring_data.batch(targets=(1, 0, 0, 1))
    result = monitoring_data.evaluation(data)
    reordered = dataclasses.replace(
        result, predictions=result.predictions[::-1]
    )
    with pytest.raises(ValueError, match="rows"):
        monitoring.snapshot(data, evaluation=reordered)
    with pytest.raises(ValueError, match="task"):
        monitoring.snapshot(data, task="regression", evaluation=result)
    with pytest.raises(ValueError, match="score"):
        monitoring.snapshot(
            data, evaluation=dataclasses.replace(result, score=0)
        )
    data.y[2] = 1
    with pytest.raises(ValueError, match="rows"):
        monitoring.snapshot(data, evaluation=result)


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_walk_forward_snapshot(task: str) -> None:
    """Use real walk-forward scores from the synthetic training fixture."""
    root = pathlib.Path(__file__).resolve().parents[1] / "examples"
    names = ("signal", "activity")
    data = dataset.read_csv(root / "observations.csv", features=names)
    later = dataset.read_csv(root / "future.csv", features=names, target=None)
    evaluation = training.evaluate(data, task=task)
    baseline = monitoring.snapshot(data, task=task, evaluation=evaluation)
    outputs = training.refit(data, task=task).predict(later)
    report = monitoring.compare(baseline, later, predictions=outputs)
    assert report.reference_loss == evaluation.score
    assert report.reference_predictions == len(evaluation.predictions)
    assert report.status == "insufficient_data"
    assert report.insufficient == (
        "feature:signal",
        "feature:activity",
        "prediction_drift",
    )
    assert report.prediction_drift is not None
    assert report.loss is None
