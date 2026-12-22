# SPDX-License-Identifier: SUL-1.0
"""Test caller-defined minimum evidence and separate episode families."""

import decimal

from falak_ml.stats import ess
from falak_ml.stats import pbo

_D = decimal.Decimal


def test_missing_candidates_produce_no_estimate() -> None:
    """Require enough trials and episodes to construct the splits."""
    matrix = [list(map(_D, [1, 2, 3, 4])), list(map(_D, [3, 1, 3, 1]))]
    assert pbo.compute_episode_pbo(matrix, n_blocks=2, min_trials=3) is None
    assert pbo.compute_episode_pbo(matrix, n_blocks=8, min_trials=2) is None
    assert pbo.compute_episode_pbo(matrix, n_blocks=2, min_trials=2) is not None


def test_episode_subsets_scored_independently() -> None:
    """Keep each family separate when one lacks sufficient observations."""
    data = list(map(_D, [1, 2, 3, 4, 1, 2, -1, -2]))
    matrix = [data, [-v for v in data]]
    groups = {"first": range(4), "second": range(4, 8), "incomplete": [1, 2]}
    estimates = pbo.compute_family_episode_pbo(
        matrix, groups, n_blocks=2, min_trials=2
    )
    assert estimates == {"first": 0, "second": 1, "incomplete": None}


def test_forward_diagnostic_ignores_duplicate_and_invalid_splits() -> None:
    """Count the midpoint decline once and divide by two effective trials."""
    data = list(map(_D, [1, 2, 3, 4, -1, -2, -3, -4]))
    cuts = list(map(_D, ["0.5", "0.5", "0.01", "0", "1"]))
    assert ess.pbo_forward_shadow(
        data, effective_trials=2, split_fractions=cuts
    ) == _D("0.5")
    assert ess.pbo_forward_shadow(data[::-1], effective_trials=2) == 0
    assert ess.pbo_forward_shadow(data, effective_trials=1) is None
    assert ess.pbo_forward_shadow(data[:3], effective_trials=5) is None
