# SPDX-License-Identifier: SUL-1.0
"""Test trial accounting across feature sets and evaluation folds."""

import decimal
import inspect

from falak_ml.stats import dsr_pbo

_D = decimal.Decimal


def test_no_fold_count_parameter() -> None:
    """Keep repeated evaluation folds out of the candidate count."""
    assert (
        "n_folds" not in inspect.signature(dsr_pbo.research_trials).parameters
    )


def test_distinct_trials() -> None:
    """Count models and feature variants with a cumulative lower bound."""
    values = dict(n_base_models=3, n_feature_variants=4)
    assert dsr_pbo.research_trials(**values) == 12
    assert dsr_pbo.research_trials(**values, cumulative_trials=8) == 12
    assert dsr_pbo.research_trials(**values, cumulative_trials=21) == 21


def test_empty_search_counts_as_one_trial() -> None:
    """Keep the minimum trial count valid for the null benchmark."""
    assert dsr_pbo.research_trials(n_base_models=0, n_feature_variants=0) == 1


def test_extra_candidates_increase_deflation() -> None:
    """Check that more candidates lower DSR for the same returns."""
    data = list(map(_D, [-3, 5, 2, -1] * 6))
    scores = [dsr_pbo.compute_dsr(data, n_trials=n) for n in (1, 2, 10, 1000)]
    assert scores[0] > scores[1] > scores[2] > scores[3] > 0
