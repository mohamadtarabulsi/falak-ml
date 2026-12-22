# SPDX-License-Identifier: SUL-1.0
"""Point-in-time Brier comparisons and signed-rank inference."""

import datetime
import decimal
import math

import pytest

from falak_ml.calibration import validation


def test_only_outcomes_known_by_the_cutoff_can_be_scored() -> None:
    """Exclude older forecasts, future forecasts and late resolutions."""
    end = datetime.datetime(2020, 1, 2, tzinfo=datetime.UTC)
    window = datetime.timedelta(days=1)
    start = end - window
    tick = datetime.timedelta(microseconds=1)
    candidate = decimal.Decimal("0.8")
    baseline = decimal.Decimal("0.6")
    forecasts = [
        validation.Forecast(start - tick, start, candidate, baseline, 0),
        validation.Forecast(start, end, candidate, baseline, 1),
        validation.Forecast(start + tick, end + tick, candidate, baseline, 1),
        validation.Forecast(end, end, candidate, baseline, 0),
        validation.Forecast(end + tick, end + tick, candidate, baseline, 1),
    ]
    cutoff = end.astimezone(datetime.timezone(datetime.timedelta(hours=4)))
    losses = validation.brier_differences(
        forecasts, as_of=cutoff, window=window
    )
    assert losses == (decimal.Decimal("-0.12"), decimal.Decimal("0.28"))


def test_invalid_forecast_or_window() -> None:
    """Disallow missing offsets, reversed times and nonbinary outcomes."""
    end = datetime.datetime(2020, 1, 2, tzinfo=datetime.UTC)
    window = datetime.timedelta(days=1)
    p = decimal.Decimal("0.4")
    with pytest.raises(ValueError):
        validation.Forecast(end, end - window, p, p, 1)
    with pytest.raises(ValueError):
        validation.Forecast(end, end, p, p, 2)
    with pytest.raises(ValueError):
        validation.brier_differences(
            [], as_of=end.replace(tzinfo=None), window=window
        )
    with pytest.raises(ValueError):
        validation.brier_differences([], as_of=end, window=-window)


def test_midrank_sign_permutations() -> None:
    """With ranks 1.5, 1.5, 3, 4 there are three lower-tail assignments."""
    sample = list(map(decimal.Decimal, (0, 1, -1, 2, 3)))
    expected = validation.SignedRank(decimal.Decimal("1.5"), 6 / 16, 4, True)
    assert validation.wilcoxon(sample) == expected
    assert validation.wilcoxon([-value for value in sample]) == expected


def test_exact_extremes_and_zeros() -> None:
    """Use both tails and give a neutral result when all pairs match."""
    sample = [decimal.Decimal(1)] * 6
    result = validation.wilcoxon(sample)
    assert result.exact
    assert result.statistic == 0
    assert result.p_value == 2 / 64
    neutral = validation.wilcoxon([decimal.Decimal(0)] * 8)
    assert neutral.sample_size == 0
    assert neutral.p_value == 1
    with pytest.raises(ValueError):
        validation.wilcoxon([])
    with pytest.raises(ValueError):
        validation.wilcoxon([decimal.Decimal("NaN")])


def test_tie_adjusted_normal_approximation() -> None:
    """Equal magnitudes reduce to a standardized difference in sign counts."""
    sample = [decimal.Decimal(1)] * 60 + [decimal.Decimal(-1)] * 40
    result = validation.wilcoxon(sample)
    assert not result.exact
    assert result.statistic == 40 * decimal.Decimal("50.5")
    assert result.p_value == pytest.approx(math.erfc(2 / math.sqrt(2)))
