# SPDX-License-Identifier: SUL-1.0
"""Small exact null controls and injected leakage checks."""

import decimal
import statistics

import numpy
import pytest

from falak_ml import canary
from falak_ml.canary import scores
from falak_ml.conformal import quantile_levels

_LABELS = (1, 0) * 80


def _constant(outcomes: scores.Labels) -> list[float]:
    return [statistics.mean(outcomes)] * len(outcomes)


def _grids(values: scores.Values) -> list[quantile_levels.Grid]:
    return [
        dict.fromkeys(quantile_levels.QUANTILE_LEVELS, value)
        for value in values
    ]


def _baseline(values: scores.Values) -> list[quantile_levels.Grid]:
    return _grids((decimal.Decimal("0.5"),) * len(values))


def test_reproducible_refit() -> None:
    """Each draw refits once with its own alignment and tied predictions."""
    calls = []

    def record(outcomes: scores.Labels) -> list[float]:
        """Captures the labels supplied to each fit."""
        calls.append(outcomes)
        return _constant(outcomes)

    draws = canary.run(numpy.array(_LABELS), fit=record, permutations=3, seed=5)
    assert len(set(calls)) == 3
    assert all(sorted(draw) == sorted(_LABELS) for draw in calls)
    assert [draw.seed for draw in draws] == [5, 6, 7]
    assert all(draw.binary.auc == 0.5 for draw in draws)
    assert all(draw.binary.brier == 0.25 for draw in draws)
    canary.run(_LABELS, fit=record, permutations=3, seed=5)
    assert calls[:3] == calls[3:]


def test_affine_leak() -> None:
    """Scaling and shifting labels still triggers the binary control."""
    with pytest.raises(canary.LeakageCanaryError, match="AUC, Brier"):
        canary.run(
            _LABELS,
            fit=lambda outcomes: [0.2 + 0.6 * value for value in outcomes],
            permutations=2,
            seed=2,
        )


def test_block_control() -> None:
    """The additional block shuffle preserves within-block dependence."""
    labels = (1, 1, 0, 0) * 30
    blocks = canary.Blocks([index // 2 for index in range(len(labels))], 2)
    calls = []

    def record(outcomes: scores.Labels) -> list[float]:
        """Captures the labels supplied to each fit."""
        calls.append(outcomes)
        return _constant(outcomes)

    draws = canary.run(
        labels, fit=record, permutations=1, seed=1, blocks=blocks
    )
    assert calls[0] != calls[1]
    assert calls[1][::2] == calls[1][1::2]
    assert len(draws) == 2
    assert draws[1].binary.auc_ceiling > draws[0].binary.auc_ceiling


def test_paired_pinball() -> None:
    """Perfect continuous leakage is caught with constant binary output."""
    values = tuple(map(decimal.Decimal, _LABELS))
    with pytest.raises(canary.LeakageCanaryError, match="pinball"):
        canary.run(
            _LABELS,
            fit=_constant,
            permutations=2,
            seed=20,
            quantiles=scores.QuantileControl(values, _grids, _baseline),
        )
    paired = canary.run(
        _LABELS,
        fit=_constant,
        permutations=1,
        seed=20,
        quantiles=scores.QuantileControl(values, _baseline, _baseline),
    )
    assert paired[0].quantiles == pytest.approx((0.25, 0.25))


def test_midrank() -> None:
    """One tie and one win yield three quarters concordance."""
    assert scores.auc_score((0, 0, 1), (0.1, 0.5, 0.5)) == 0.75


@pytest.mark.parametrize("value", [float("inf"), float("nan"), -0.1, 1.1])
def test_invalid_probability(value: float) -> None:
    """Invalid probabilities cannot pass the control.

    Args:
        value: Nonfinite or out-of-range probability.
    """
    with pytest.raises(ValueError):
        scores.binary_score((1, 0), [0.1, value], 3.0)


def test_invalid_inputs() -> None:
    """Bad shapes, absent classes and empty draws fail closed."""
    for sample in ((), (1,), (0, 2), (1, 0, 2)):
        with pytest.raises(ValueError):
            canary.run(sample, fit=_constant, permutations=1, seed=0)
    with pytest.raises(ValueError):
        canary.run(_LABELS, fit=_constant, permutations=0, seed=0)
    with pytest.raises(ValueError):
        canary.run(_LABELS, fit=lambda _: [], permutations=1, seed=0)
    with pytest.raises(ValueError):
        canary.run(
            _LABELS,
            fit=_constant,
            permutations=1,
            seed=0,
            blocks=canary.Blocks([1, 2], 1),
        )


def test_balanced_labels_with_fixed_predictions() -> None:
    """A tiny chance improvement has nonzero paired sampling error."""
    values = tuple(map(decimal.Decimal, _LABELS))
    fixed = tuple(map(decimal.Decimal, ("0.499", "0.501"))) * 80
    control = scores.QuantileControl(values, lambda _: _grids(fixed), _baseline)
    results = canary.run(
        _LABELS,
        fit=lambda _: list(map(float, fixed)),
        permutations=1,
        seed=1,
        quantiles=control,
    )
    assert len(results) == 1
    draw = results[0]
    assert draw.binary.brier_floor < draw.binary.brier < 0.25
    assert draw.quantiles is not None
    assert draw.quantiles[1] < draw.quantiles[0] < 0.25
