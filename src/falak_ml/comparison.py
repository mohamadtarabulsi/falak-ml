# SPDX-License-Identifier: SUL-1.0
"""Pairs held-out losses and resamples contiguous blocks of decision times."""

import dataclasses
import math
import statistics

import numpy as np
from numpy import typing as npt

from falak_ml import training
from falak_ml.cv import intervals

_Array = npt.NDArray[np.float64]
_TASKS = {"Brier score": "binary", "Mean absolute error": "regression"}


@dataclasses.dataclass(frozen=True)
class PairedComparison:
    """Observation-weighted losses and a percentile interval for their gap.

    Attributes:
        metric: Name of the common loss.
        observations: Number of matched prediction rows.
        timestamps: Distinct decision instants, counting ties once.
        candidate_score: Mean candidate loss.
        benchmark_score: Mean benchmark loss.
        difference: Mean paired loss difference. Negative favors candidate.
        lower: Lower endpoint of the two-sided interval.
        upper: Upper endpoint of the two-sided interval.
        block_size: Length of each circular block in distinct timestamps.
        confidence: Nominal coverage.
        resamples: Number of bootstrap replicates.
        seed: Seed used to sample block starts.
    """

    metric: str
    observations: int
    timestamps: int
    candidate_score: float
    benchmark_score: float
    difference: float
    lower: float
    upper: float
    block_size: int
    confidence: float
    resamples: int
    seed: int


def _integer(value: int, minimum: int) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum
    )


def _validate(
    block_size: int, confidence: float, resamples: int, seed: int
) -> None:
    if not _integer(block_size, 1):
        raise ValueError("block_size must be a positive integer")
    if not _integer(seed, 0):
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(confidence, (int, float)) or not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between zero and one")
    if not _integer(resamples, 100) or confidence > 1 - 2 / resamples:
        raise ValueError("Use at least 100 resamples and one per tail")


def _groups(evaluation: training.Evaluation) -> npt.NDArray[np.int64]:
    """Returns the start of each timestamp in strictly ordered test rows."""
    starts = []
    folds = set()
    last_time = None
    last_row = last_fold = -1
    for i, row in enumerate(evaluation.predictions):
        when = intervals.utc(row.decision_time)
        if (
            not _integer(row.row, 0)
            or not _integer(row.fold, 0)
            or row.row <= last_row
            or row.fold < last_fold
            or (last_time is not None and when < last_time)
        ):
            raise ValueError("Expected unique rows in chronological fold order")
        if when != last_time:
            starts.append(i)
        elif row.fold != last_fold:
            raise ValueError("A decision time cannot span folds")
        folds.add(row.fold)
        last_time, last_row, last_fold = when, row.row, row.fold
    if not _integer(evaluation.folds, 1) or len(folds) != evaluation.folds:
        raise ValueError("Inconsistent number of folds")
    return np.asarray(starts, dtype=np.int64)


def _align(left: training.Evaluation, right: training.Evaluation) -> None:
    if (
        left.metric != right.metric
        or len(left.predictions) != len(right.predictions)
        or left.dataset_fingerprint != right.dataset_fingerprint
    ):
        raise ValueError("Expected the same metric, dataset and test rows")
    _groups(right)
    for a, b in zip(left.predictions, right.predictions, strict=True):
        if (
            a.fold != b.fold
            or a.row != b.row
            or intervals.utc(a.decision_time) != intervals.utc(b.decision_time)
            or a.actual != b.actual
        ):
            raise ValueError("Mismatched test folds, rows, times or outcomes")


def _differences(
    candidate: training.Evaluation, benchmark: training.Evaluation | None
) -> tuple[float, float, _Array]:
    """Validates the forecasts and recomputes all losses from paired rows."""
    task = _TASKS.get(candidate.metric)
    if task is None:
        raise ValueError("Expected Brier score or Mean absolute error")
    rows = candidate.predictions
    first = training.score(rows, task)
    if benchmark is None:
        second = training.score(rows, task, reference=True)
        other = np.array([row.reference for row in rows], dtype=float)
    else:
        _align(candidate, benchmark)
        second = training.score(benchmark.predictions, task)
        other = np.array(
            [row.prediction for row in benchmark.predictions], dtype=float
        )
    actual = np.array([row.actual for row in rows], dtype=float)
    estimates = np.array([row.prediction for row in rows], dtype=float)
    if task == "binary":
        delta = (estimates - actual) ** 2 - (other - actual) ** 2
    else:
        delta = np.abs(estimates - actual) - np.abs(other - actual)
    return first, second, delta


def _percentile(samples: _Array, probability: float) -> float:
    """Interpolates sorted means without subtracting opposite extremes."""
    index = (len(samples) - 1) * probability
    lower = float(samples[math.floor(index)])
    upper = float(samples[math.ceil(index)])
    fraction = index - math.floor(index)
    if lower < 0 < upper:
        return lower * (1 - fraction) + upper * fraction
    return lower + (upper - lower) * fraction


def _interval(
    differences: _Array,
    starts: npt.NDArray[np.int64],
    block_size: int,
    confidence: float,
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    """Sums whole time groups before sampling, retaining row weights."""
    size = len(starts)
    if size < 2 * block_size:
        raise ValueError("Need at least two blocks of distinct timestamps")
    # Every finite float has a power-of-two denominator. Use the largest
    # as a common denominator so Python integer prefixes preserve tiny blocks
    # after outliers and sums of signed blocks can cancel exactly.
    ratios = [float(value).as_integer_ratio() for value in differences]
    unit = max(denominator for _, denominator in ratios)
    integers = np.array([n * (unit // d) for n, d in ratios], dtype=object)
    totals = np.add.reduceat(integers, starts)
    counts = np.diff(np.append(starts, len(differences)))
    losses = np.cumsum(np.r_[0, totals, totals[:block_size]])
    weights = np.cumsum(np.r_[0, counts, counts[:block_size]])
    lengths = np.full(math.ceil(size / block_size), block_size)
    lengths[-1] = size - (len(lengths) - 1) * block_size
    rng = np.random.default_rng(seed)
    samples = np.empty(resamples)
    # Batch by the number of block starts, independent of the row count.
    batch = max(1, 250_000 // len(lengths))
    for start in range(0, resamples, batch):
        stop = min(start + batch, resamples)
        left = rng.integers(size, size=(stop - start, len(lengths)))
        right = left + lengths
        numerator = (losses[right] - losses[left]).sum(axis=1)
        denominator = (weights[right] - weights[left]).sum(axis=1)
        samples[start:stop] = [
            total / (unit * int(count))
            for total, count in zip(numerator, denominator, strict=True)
        ]
    samples.sort()
    tail = (1 - confidence) / 2
    return _percentile(samples, tail), _percentile(samples, 1 - tail)


def paired(
    candidate: training.Evaluation,
    benchmark: training.Evaluation | None = None,
    *,
    block_size: int,
    confidence: float = 0.95,
    resamples: int = 5000,
    seed: int = 42,
) -> PairedComparison:
    """Estimates a paired loss gap by circular moving-block bootstrap.

    Each draw concatenates uniformly sampled contiguous time blocks, wrapping
    at the end and truncating the final block to the original timestamp count.
    Rows at the same instant stay together. Each row has equal weight within
    a draw. Inference assumes a roughly stationary series of loss gaps with
    dependence captured by the block length. It conditions on the forecasts.

    Args:
        candidate: Held-out predictions in chronological row order.
        benchmark: Matching evaluation, or None for candidate's fold constants.
        block_size: Distinct decision times per block. Choose before testing.
        confidence: Nominal two-sided confidence level, strictly in (0, 1).
        resamples: At least 100 draws with at least one expected in each tail.
        seed: Nonnegative random seed.

    Returns:
        Losses recomputed from predictions and an approximate percentile
        interval for candidate loss minus benchmark loss.

    Raises:
        ValueError: Unpaired or invalid predictions, unsupported settings,
            or fewer than two blocks of distinct timestamps.
    """
    _validate(block_size, confidence, resamples, seed)
    starts = _groups(candidate)
    first, second, delta = _differences(candidate, benchmark)
    lower, upper = _interval(
        delta, starts, block_size, confidence, resamples, seed
    )
    return PairedComparison(
        metric=candidate.metric,
        observations=len(delta),
        timestamps=len(starts),
        candidate_score=first,
        benchmark_score=second,
        difference=statistics.mean(map(float, delta)),
        lower=lower,
        upper=upper,
        block_size=block_size,
        confidence=confidence,
        resamples=resamples,
        seed=seed,
    )
