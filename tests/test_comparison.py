# SPDX-License-Identifier: SUL-1.0
"""Checks paired loss intervals against direct resampling of test rows."""

import dataclasses
import datetime
import math
import statistics
import sys

import hypothesis
from hypothesis import strategies as st
import numpy as np
import pytest

from falak_ml import comparison
from falak_ml import training

_ORIGIN = datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC)


def _regression(clusters) -> training.Evaluation:
    """Constructs exact signed loss gaps with unequal numbers of tied rows."""
    rows = []
    for index, cluster in enumerate(clusters):
        when = _ORIGIN + datetime.timedelta(days=index)
        for gap in cluster:
            rows.append(
                training.Prediction(
                    0, len(rows), when, 0.0, max(0.0, gap), max(0.0, -gap)
                )
            )
    return training.Evaluation(
        tuple(rows),
        1,
        "Mean absolute error",
        training.score(rows, "regression"),
    )


@hypothesis.settings(max_examples=60, deadline=None)
@hypothesis.given(
    clusters=st.lists(
        st.lists(st.integers(-100, 100), min_size=1, max_size=4),
        min_size=2,
        max_size=15,
    ),
    data=st.data(),
)
def test_bootstrap_matches_resampling_individual_groups(clusters, data) -> None:
    """Resample rows directly with ties and truncated final blocks."""
    size = len(clusters)
    block = data.draw(st.integers(1, size // 2))
    seed = data.draw(st.integers(0, 10000))
    result = comparison.paired(
        _regression(clusters),
        block_size=block,
        seed=seed,
        resamples=100,
        confidence=0.9,
    )
    starts = np.random.default_rng(seed).integers(
        size, size=(100, math.ceil(size / block))
    )
    direct = []
    for sample in starts:
        times = [(s + j) % size for s in sample for j in range(block)]
        losses = [gap for i in times[:size] for gap in clusters[i]]
        direct.append(statistics.fmean(losses))
    gaps = [gap for group in clusters for gap in group]
    assert result.timestamps == size
    assert result.observations == len(gaps)
    assert result.difference == statistics.mean(gaps)
    np.testing.assert_allclose(
        [result.lower, result.upper],
        np.quantile(direct, [0.05, 0.95]),
        atol=1e-12,
    )


def test_binary_loses_less_and_reverses_when_swapped() -> None:
    """The same bootstrap draws reverse interval endpoints when swapped."""
    rows = tuple(
        training.Prediction(
            i // 4,
            i,
            _ORIGIN + datetime.timedelta(days=i),
            i % 2,
            0.1 if i % 2 == 0 else 0.8,
            0.5,
        )
        for i in range(8)
    )
    candidate = training.Evaluation(rows, 2, "Brier score", 0.025)
    benchmark = dataclasses.replace(
        candidate,
        predictions=tuple(
            dataclasses.replace(row, prediction=0.5) for row in rows
        ),
        score=0.25,
    )
    together = comparison.paired(candidate, benchmark, block_size=3)
    reverse = comparison.paired(benchmark, candidate, block_size=3)
    assert together == comparison.paired(candidate, block_size=3)
    assert together.candidate_score == pytest.approx(0.025)
    assert together.benchmark_score == 0.25
    assert together.difference == pytest.approx(-0.225)
    assert together.lower < together.upper < 0
    assert reverse.lower == pytest.approx(-together.upper)
    assert reverse.upper == pytest.approx(-together.lower)


@pytest.mark.parametrize("metric", ["Brier score", "Mean absolute error"])
def test_unsigned_inputs_keep_signed_errors(metric) -> None:
    """NumPy unsigned integers must be widened before subtraction."""
    rows = tuple(
        training.Prediction(
            0,
            i,
            _ORIGIN + datetime.timedelta(days=i),
            np.uint8(1),
            np.uint8(0),
            np.uint8(1),
        )
        for i in range(6)
    )
    evaluation = training.Evaluation(rows, 1, metric, 1.0)
    gap = comparison.paired(evaluation, block_size=1)
    assert gap.candidate_score == gap.difference == 1.0
    assert gap.benchmark_score == 0.0


@pytest.mark.parametrize("block", [1, 2, 3])
def test_small_blocks_after_outlier_preserve_their_losses(block) -> None:
    """Every draw excluding the outlier has mean loss exactly one."""
    evaluation = _regression([[1e30], [1.0], [1.0], [1.0], [1.0], [1.0]])
    gap = comparison.paired(evaluation, block_size=block)
    assert gap.lower == 1.0


def test_interpolate_opposite_signs_at_extreme_scale() -> None:
    """The percentile halfway between opposite bootstrap means is zero."""
    bound = sys.float_info.max
    evaluation = _regression([[-bound], [bound], [bound]])
    draws = np.random.default_rng(42).integers(3, size=(100, 3))
    negative = int(np.count_nonzero((draws == 0).sum(axis=1) >= 2))
    probability = (negative - 0.5) / 99
    gap = comparison.paired(
        evaluation,
        block_size=1,
        confidence=1 - 2 * probability,
        resamples=100,
        seed=42,
    )
    assert abs(gap.lower / bound) < 1e-14


def test_accept_exactly_one_expected_draw_per_tail() -> None:
    """Subtracting confidence first would round this below one draw."""
    gap = comparison.paired(
        _regression([[0], [1]]),
        block_size=1,
        confidence=0.9875,
        resamples=160,
    )
    assert gap.difference == 0.5


def test_extreme_and_constant_differences() -> None:
    """Resampling valid absolute errors must not overflow their mean."""
    bound = sys.float_info.max
    evaluation = _regression([[bound, bound], [bound], [bound], [bound]])
    result = comparison.paired(evaluation, block_size=2)
    assert result.lower == result.upper == result.difference == bound
    equal = comparison.paired(evaluation, evaluation, block_size=2)
    assert equal.lower == equal.upper == equal.difference == 0.0


@pytest.mark.parametrize(
    "options",
    [
        {"block_size": True},
        {"block_size": 0},
        {"block_size": 2},
        {"seed": -1},
        {"confidence": 1.0},
        {"confidence": math.nan},
        {"resamples": 99},
        {"confidence": 0.999, "resamples": 100},
    ],
)
def test_reject_invalid_bootstrap_options(options) -> None:
    """The three timestamps cannot support two blocks of length two."""
    evaluation = _regression([[0, 0], [1], [-1, -1]])
    with pytest.raises(ValueError):
        comparison.paired(evaluation, **{"block_size": 1, **options})


@pytest.mark.parametrize(
    "changes",
    [
        {"row": 0},
        {"decision_time": _ORIGIN - datetime.timedelta(days=1)},
        {"decision_time": _ORIGIN, "fold": 1},
        {"fold": -1},
        {"reference": None},
        {"prediction": math.nan},
    ],
)
def test_reject_invalid_rows(changes) -> None:
    """Corrupt row, timestamp, fold and forecast inputs fail closed."""
    result = _regression([[2], [-1]])
    first, last = result.predictions
    bad = dataclasses.replace(
        result, predictions=(first, dataclasses.replace(last, **changes))
    )
    with pytest.raises(ValueError):
        comparison.paired(bad, block_size=1)


def test_reject_incomparable_evaluations() -> None:
    """Even a single row mismatch invalidates the paired comparison."""
    result = _regression([[0], [1]])
    first, last = result.predictions
    for changes in (
        {"metric": "Brier score"},
        {"folds": 2},
        {"dataset_fingerprint": "different"},
        {"predictions": (first,)},
        {"predictions": (first, dataclasses.replace(last, actual=0.1))},
        {"predictions": (first, dataclasses.replace(last, row=3))},
    ):
        with pytest.raises(ValueError):
            comparison.paired(
                result, dataclasses.replace(result, **changes), block_size=1
            )
    with pytest.raises(ValueError, match="Brier"):
        comparison.paired(
            dataclasses.replace(result, metric="custom"), block_size=1
        )
