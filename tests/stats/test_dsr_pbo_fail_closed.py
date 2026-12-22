# SPDX-License-Identifier: SUL-1.0
"""Test DSR safeguards and per-observation inference."""

import decimal
import inspect

import pytest

from falak_ml.stats import dsr_pbo

_D = decimal.Decimal


def test_short_flat_and_zero_mean_samples() -> None:
    """Award no confidence to inadequate or zero-signal samples."""
    for data in ([], [1, 2, 3], [1] * 8, [-1, 1] * 5):
        assert dsr_pbo.compute_dsr(list(map(_D, data))) == 0


def test_no_annualization_parameter() -> None:
    """Keep annualization options separate from DSR inference."""
    assert (
        "periods_per_year"
        not in inspect.signature(dsr_pbo.compute_dsr).parameters
    )


def test_inference_is_per_observation() -> None:
    """Match the result for an explicit per-observation Sharpe ratio."""
    data = list(map(_D, [-1, 3, 0, 2, -2] * 10))
    per_period = dsr_pbo.sharpe_from_returns(data, periods_per_year=1)
    score = dsr_pbo.compute_dsr(data, n_trials=7)
    assert score > 0
    assert score == dsr_pbo.compute_dsr(data, n_trials=7, sharpe=per_period)


def test_stronger_signal_increases_score() -> None:
    """Raise the mean at constant dispersion and check that DSR rises."""
    weak = list(map(_D, [-5, 6, 0, 1] * 8))
    strong = [x + 2 for x in weak]
    assert dsr_pbo.compute_dsr(strong) > dsr_pbo.compute_dsr(weak)


def test_invalid_trial_count_even_with_zero_mean() -> None:
    """Validate trial count before taking the zero-mean shortcut."""
    with pytest.raises(ValueError):
        dsr_pbo.compute_dsr(list(map(_D, [-1, 1] * 5)), n_trials=0)
