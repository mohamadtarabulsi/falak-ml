# SPDX-License-Identifier: SUL-1.0
"""Checks leakage diagnostics against known and innocuous patterns."""

import dataclasses
import datetime

import numpy as np
import pytest
from numpy import typing as npt

from falak_ml import dataset
from falak_ml import leakage
from falak_ml import schema

_DAY = datetime.timedelta(days=1)
_START = datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC)
_VARIED = np.random.default_rng(0).integers(0, 30, 21).astype(float)
_YES_NO = np.array([0, 1, 1, 0, 1, 0, 0] * 3, dtype=float)


def _history(
    target: npt.ArrayLike, **features: npt.ArrayLike
) -> dataset.Dataset:
    values = np.asarray(target, dtype=float)
    times = tuple(_START + i * _DAY for i in range(len(values)))
    return dataset.Dataset(
        decision_times=times,
        available_at=tuple(t - _DAY / 2 for t in times),
        label_ends=tuple(t + _DAY for t in times),
        features=tuple(features),
        target="target",
        x=np.column_stack(list(features.values())),
        y=values,
    )


def test_copies_and_extreme_recoding() -> None:
    """Copies can survive renaming, sign changes and unit conversions."""
    target = np.array([-1.0, -0.0, 0.0, 1.0])
    data = _history(
        target,
        outcome=target,
        again=target + 0.0,
        encoded=-np.finfo(float).max * target,
        fixed=np.zeros(4),
    )
    assert leakage.scan(data) == (
        leakage.Finding("outcome", "target_copy", 4),
        leakage.Finding("again", "duplicate_feature", 4, "outcome"),
        leakage.Finding("again", "target_copy", 4),
        leakage.Finding("encoded", "affine_target", 4),
    )


def test_hash_collision(monkeypatch: pytest.MonkeyPatch) -> None:
    """The duplicate check compares values even when all hashes agree."""
    monkeypatch.setattr(leakage, "hash", lambda _: 0, raising=False)
    data = _history(
        [0, 1, 0, 1],
        first=[1, 2, 3, 4],
        second=[1, 2, 3, 5],
        third=[1, 2, 3, 5],
    )
    assert leakage.scan(data) == (
        leakage.Finding("third", "duplicate_feature", 4, "second"),
    )


def test_proxies_and_minimum_support() -> None:
    """Only well-supported relationships trigger the weaker rules."""
    assert leakage.scan(_history([0, 1], inverted=[1, 0])) == (
        leakage.Finding("inverted", "affine_target", 2),
    )
    assert not leakage.scan(_history([0, 1], sensor=[0, 10]))
    sequence = np.arange(20)
    target = sequence % 2
    data = _history(target, code=-target * 20 + sequence)
    assert leakage.scan(data) == (
        leakage.Finding("code", "class_separation", 20),
    )
    values = sequence + 0.1 * target
    assert leakage.scan(_history(sequence, proxy=values)) == (
        leakage.Finding("proxy", "near_perfect_correlation", 20),
    )
    assert not leakage.scan(_history(sequence[1:], proxy=values[1:]))
    assert not leakage.scan(_history(np.ones(20), fixed=np.ones(20)))
    assert not leakage.scan(_history(sequence > 15, code=sequence))


def test_adjacent_availability_and_time_ties() -> None:
    """The last outcome can be valid when published after resolution."""
    target = np.array([5, 1, 5, 7, 6, 8, 4, 9, 3])
    data = _history(target, lead=np.roll(target, -1), lag=np.roll(target, 1))
    lead = leakage.Finding("lead", "next_target", 8)
    lag = leakage.Finding("lag", "unresolved_previous_target", 8)
    assert leakage.scan(data) == (lead, lag)
    resolved = tuple(t + _DAY / 2 for t in data.decision_times)
    assert leakage.scan(dataclasses.replace(data, label_ends=resolved)) == (
        lead,
    )
    tied = (data.decision_times[1], *data.decision_times[1:])
    assert not leakage.scan(dataclasses.replace(data, decision_times=tied))


@pytest.mark.parametrize("scale, start", [(2, 1), (-3, 7), (1e-200, 0)])
@pytest.mark.parametrize("target", [_VARIED, _YES_NO], ids=["sales", "yes no"])
def test_adjacent_outcomes_in_other_units(
    target: npt.NDArray[np.float64], scale: float, start: float
) -> None:
    """A copy of the next or an open outcome shows in any linear unit."""
    values = scale * target + start
    lead, lag = np.roll(values, -1), np.roll(values, 1)
    assert leakage.scan(_history(target, lead=lead, lag=lag)) == (
        leakage.Finding("lead", "next_target", 20),
        leakage.Finding("lag", "unresolved_previous_target", 20),
    )
    assert not leakage.scan(_history(target[1:], lead=lead[1:], lag=lag[1:]))


def test_adjacent_outcomes_that_are_no_copy() -> None:
    """Rare events, near misses and columns that change once stay quiet."""
    rare = np.zeros(40)
    rare[[7, 19, 22, 35]] = 1
    assert not leakage.scan(_history(rare, lead=5 * np.roll(rare, -1)))
    lead = 2 * np.roll(_VARIED, -1)
    lead[8] += 1e-6
    # Only the last value differs, so the compared part is constant.
    last = np.eye(21)[-1]
    assert not leakage.scan(_history(_VARIED, lead=lead, last=last))
    assert not leakage.scan(_history(_VARIED, first=last[::-1]))


def test_publication_precedes_row_availability() -> None:
    """Check the specific feature even when the full row arrived later."""
    target = np.array([5, 1, 5, 7, 6, 8, 4, 9, 3])
    data = _history(target, lag=np.roll(target, 1))
    delayed = dataclasses.replace(
        data, label_ends=tuple(t + _DAY / 2 for t in data.decision_times)
    )
    assert not leakage.scan(delayed)
    spec = schema.FeatureSchema(
        (schema.Feature("lag", "sensor", "v1", "count"),)
    )
    times = tuple((t - _DAY,) for t in data.decision_times)
    published = dataclasses.replace(delayed, schema=spec, feature_times=times)
    assert leakage.scan(published) == (
        leakage.Finding("lag", "unresolved_previous_target", 8),
    )


def test_bad_inputs() -> None:
    """Unavailable features and missing labels cannot pass a scan."""
    data = _history([0, 1], signal=[1, 0])
    with pytest.raises(ValueError, match="labeled"):
        leakage.scan(
            dataclasses.replace(data, target=None, y=None, label_ends=())
        )
    with pytest.raises(ValueError):
        leakage.scan(dataclasses.replace(data, available_at=data.label_ends))
    with pytest.raises(ValueError):
        leakage.scan(dataclasses.replace(data, y=np.array([0.0, np.nan])))
