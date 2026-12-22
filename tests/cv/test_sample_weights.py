# SPDX-License-Identifier: SUL-1.0
"""Checks sample attribution, overlap, decay and normalization."""

import datetime
import math
import statistics

import pytest

from falak_ml.cv import sample_weights

_START = datetime.datetime(2024, 4, 8, tzinfo=datetime.UTC)
_HOUR = datetime.timedelta(hours=1)


def _hours(*offsets: int) -> list[datetime.datetime]:
    """Returns UTC timestamps at the given hour offsets."""
    return [_START + i * _HOUR for i in offsets]


def test_inverse_concurrency_integrates_over_realized_duration() -> None:
    """Checks that only active labels in the same series share weight."""
    weights = sample_weights.compute_sample_weights(
        _hours(0, 1, 1, 2, 3),
        label_ends=_hours(4, 2, 3, 2, 4),
        series_ids=["x", "x", "x", "x", "y"],
        normalize=False,
    )
    # During successive hours the first series has 1, 3, 2, 1 active rows.
    assert weights == pytest.approx(
        [(1 + 1 / 3 + 1 / 2 + 1) / 4, 1 / 3, (1 / 3 + 1 / 2) / 2, 1, 1]
    )


def test_half_life_uses_latest_decision_even_when_unsorted() -> None:
    """Checks decay from the newest decision in an unordered sample."""
    times = _hours(2, 0, 1)
    weights = sample_weights.compute_sample_weights(
        times, label_ends=times, half_life=_HOUR, normalize=False
    )
    assert weights == [1, 0.25, 0.5]


def test_return_attribution_caps_extreme_magnitudes() -> None:
    """Checks that a large loss receives the capped absolute weight."""
    times = _hours(*range(21))
    returns = list(range(1, 21)) + [-10000]
    weights = sample_weights.compute_sample_weights(
        times, label_ends=times, realized_returns=returns
    )
    assert statistics.fmean(weights) == pytest.approx(1)
    assert weights[-1] == pytest.approx(weights[-2])
    assert weights[9] / weights[-1] == pytest.approx(0.5)


def test_interpolated_cap_floor_and_missing_returns() -> None:
    """Checks the interpolated return cap and the floor for missing data."""
    times = _hours(0, 1, 2)
    weights = sample_weights.compute_sample_weights(
        times, label_ends=times, realized_returns=[None, -1, 3]
    )
    cap = 1 + 0.90 * (3 - 1)
    assert weights[2] / weights[1] == pytest.approx(cap)
    assert weights[0] / weights[1] == pytest.approx(0.1 * (cap + 1) / 3)


def test_liquidity_uses_lowest_positive_log_for_missing() -> None:
    """Checks the liquidity floor for missing and negative observations."""
    times = _hours(0, 1, 2, 3)
    weights = sample_weights.compute_sample_weights(
        times, label_ends=times, liquidity=[None, -1, 1, 3]
    )
    assert weights == pytest.approx([0.8, 0.8, 0.8, 1.6])


def test_inactive_factors_are_neutral() -> None:
    """Checks that unusable factors leave equal weights unchanged."""
    times = _hours(0, 1)
    weights = sample_weights.compute_sample_weights(
        times, label_ends=times, liquidity=[None, 0], realized_returns=[0, None]
    )
    assert weights == [1, 1]
    assert sample_weights.compute_sample_weights([], label_ends=[]) == []


def test_combined_weights_are_multiplicative_and_unit_mean() -> None:
    """Checks that factors multiply before normalization to a mean of one."""
    times = _hours(0, 1)
    weights = sample_weights.compute_sample_weights(
        times,
        label_ends=times,
        liquidity=[1, 3],
        realized_returns=[-1, 1],
        half_life=_HOUR,
    )
    assert weights == pytest.approx([0.4, 1.6])


@pytest.mark.parametrize(
    "options",
    [
        {"series_ids": [None]},
        {"liquidity": [math.inf]},
        {"realized_returns": [math.nan]},
        {"half_life": datetime.timedelta()},
        {"series_ids": []},
        {"liquidity": []},
        {"realized_returns": []},
    ],
)
def test_invalid_factors_fail(options: dict[str, object]) -> None:
    """Rejects invalid values and misaligned weight inputs.

    Args:
        options: Invalid weighting arguments for a single observation.
    """
    with pytest.raises(ValueError):
        sample_weights.compute_sample_weights(
            [_START], label_ends=[_START], **options
        )
