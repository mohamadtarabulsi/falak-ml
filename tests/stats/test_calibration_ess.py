# SPDX-License-Identifier: SUL-1.0
"""Test intraclass correlation and clustered effective counts."""

import decimal
import random

import pytest

from falak_ml.stats import ess

_D = decimal.Decimal


def test_perfect_clusters_reduce_to_group_count() -> None:
    """Recover the group count for equal, perfectly correlated clusters."""
    labels = [i // 10 for i in range(100)]
    outcomes = [i % 2 for i in labels]
    assert ess.rho_bar_icc(outcomes, labels) == 1
    axes = {"cluster": labels, "individual": range(100)}
    assert ess.worst_channel_rho(outcomes, axes) == 1
    assert ess.kish_ess_deff(outcomes, axis_keys=axes) == 10


def test_independent_seeded_outcomes_keep_most_observations() -> None:
    """Check that independent draws incur only a small design penalty."""
    generator = random.Random(8123)
    data = [generator.randrange(2) for _ in range(1000)]
    groups = [index // 10 for index in range(1000)]
    assert ess.kish_ess_deff(data, axis_keys={"g": groups}) > 800


def test_degenerate_and_negative_correlations() -> None:
    """Bound negative ICC at zero and handle constant groups explicitly."""
    data = [0, 1, 0, 1]
    assert ess.rho_bar_icc(data, [1, 1, 2, 2]) == 0
    assert ess.rho_bar_icc(data, [0] * 4) == 1
    assert ess.rho_bar_icc(data, range(4)) == 0
    assert ess.rho_bar_icc([1] * 4, [1, 1, 2, 2]) == 1
    assert ess.kish_ess_deff([], axis_keys={}) == 0
    assert ess.kish_ess_deff(data, axis_keys={}, factor_rho=_D(1)) == 2
    with pytest.raises(ValueError):
        ess.rho_bar_icc([], [])
    with pytest.raises(ValueError):
        ess.kish_ess_deff(data, axis_keys={"g": [0]})


def test_missing_keys_are_separate_singletons() -> None:
    """Give each missing group label its own independent cluster."""
    data = [1, 0, 0, 1, 1, 0, 1, 1]
    absent = [None, None, 0, 0, 1, 1, None, None]
    explicit = [2, 3, 0, 0, 1, 1, 4, 5]
    assert ess.rho_bar_icc(data, absent) == ess.rho_bar_icc(data, explicit)
    assert ess.kish_ess_deff(
        data, axis_keys={"g": absent}
    ) == ess.kish_ess_deff(data, axis_keys={"g": explicit})


def test_unequal_sizes_use_size_biased_mean() -> None:
    """Weight larger clusters by their share of observations."""
    labels = [0] * 2 + [1] * 6
    # Effective size at ICC=1 is (2+6)^2 / (2^2 + 6^2).
    assert ess.kish_ess_deff(labels, axis_keys={"g": labels}) == _D("1.6")
