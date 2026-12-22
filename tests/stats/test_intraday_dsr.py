# SPDX-License-Identifier: SUL-1.0
"""Test combined dependence adjustments on aligned return series."""

import decimal

import pytest

from falak_ml.stats import dsr_pbo

_D = decimal.Decimal


@pytest.mark.parametrize("values", [[0] * 8, [1, 2, 3], []])
def test_serial_measure_required(values: list[int]) -> None:
    """Reject intraday estimates without usable serial dependence data.

    Args:
        values: Constant, short or empty return series.
    """
    with pytest.raises(ValueError):
        dsr_pbo.intraday_dsr(
            list(map(_D, values)),
            n_trials=2,
            kish_ess=_D(3),
            uniqueness_ess=_D(3),
        )


@pytest.mark.parametrize("kish,unique", [(None, _D(3)), (_D(3), None)])
def test_cluster_and_overlap_measures_required(
    kish: _D | None, unique: _D | None
) -> None:
    """Require both cluster and overlap estimates for intraday DSR.

    Args:
        kish: Cluster-adjusted sample size, if available.
        unique: Overlap-adjusted sample size, if available.
    """
    with pytest.raises(ValueError):
        dsr_pbo.intraday_dsr(
            list(map(_D, [-1, 3] * 6)),
            n_trials=2,
            kish_ess=kish,
            uniqueness_ess=unique,
        )


def test_intraday_uses_smallest_candidate() -> None:
    """Let overlap limit the sample when clustering imposes no penalty."""
    data = list(map(_D, [-1, 3] * 10))
    kish = dsr_pbo.kish_deff_ess_candidate(
        data, axis_keys={"group": [i // 2 for i in range(20)]}
    )
    assert kish == 20
    score = dsr_pbo.intraday_dsr(
        data, n_trials=4, kish_ess=kish, uniqueness_ess=_D(5)
    )
    assert score == dsr_pbo.compute_dsr(data, n_trials=4, n_eff=_D(5))
