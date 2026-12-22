# SPDX-License-Identifier: SUL-1.0
"""Check dynamic partition windows against direct calendar slices."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.partitioned import partitioned_lag_features


def test_spike_leaving_partition():
    """A spike outside a window must not distort that window's deviation."""
    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2025", periods=9),
            "y": [1e16, 1, 2, 3, 4, 5, 6, 7, 8],
            "known_at": "2024-01-01",
            "tag": 1,
        }
    )
    output = partitioned_lag_features(
        frame,
        partition_by=["tag"],
        lag_transforms={1: [lt.RollingStd(3), lt.SeasonalRollingStd(2, 3)]},
    )
    np.testing.assert_allclose(output.iloc[4:, 2], 1.0)
    np.testing.assert_allclose(output.iloc[6:, 3], 2.0)


def _expected(values, tags, period, width, pool, aggregate):
    """Slice windows directly without sharing partial sums between dates."""
    output = []
    for i, row in enumerate(tags):
        for end, key in enumerate(row, -1):
            group = slice(None) if pool else slice(i, i + 1)
            seen = []
            for day in range(end, max(-1, end - period * width), -period):
                match = tags[group, day] == key
                data = values[group, day][match]
                if aggregate and len(data):
                    data = [np.sum(data)]
                seen.extend(data)
            output.append(
                [
                    np.sum(seen) if seen else np.nan,
                    np.mean(seen) if seen else np.nan,
                    np.std(seen, ddof=1) if len(seen) > 1 else np.nan,
                ]
            )
    return output


@pytest.mark.parametrize(
    "pool, aggregate", [(False, None), (True, None), (True, "sum")]
)
@pytest.mark.parametrize("period, width", [(1, 2), (3, 5), (7, 6), (1, 100)])
def test_sparse_labels(pool, aggregate, period, width):
    """Cover repeated timestamps, sparse matching, partial and full blocks."""
    rng = np.random.default_rng(311)
    values = rng.normal(size=(5, 51))
    tags = rng.integers(0, 4, size=values.shape)
    dates = pd.date_range("2025", periods=values.shape[1])
    frame = pd.DataFrame(
        {
            "ds": np.tile(dates, len(values)),
            "unique_id": np.repeat(np.arange(len(values)), len(dates)),
            "y": values.ravel(),
            "tag": tags.ravel(),
            "known_at": "2024-01-01",
        }
    )
    request = [
        transform(period, width, min_samples=1)
        for transform in (
            lt.SeasonalRollingSum,
            lt.SeasonalRollingMean,
            lt.SeasonalRollingStd,
        )
    ]
    result = partitioned_lag_features(
        frame,
        partition_by=["tag"],
        lag_transforms={1: request},
        groupby=[] if pool else None,
        time_agg=aggregate,
    )
    expected = _expected(values, tags, period, width, pool, aggregate)
    np.testing.assert_allclose(result.iloc[:, 2:], expected, atol=1e-13)


def test_same_windows_with_different_minimums_and_interleaved_ages():
    """Shared window computation preserves output order and local thresholds."""
    dates = pd.date_range("2025-03-01", periods=24)
    frame = pd.DataFrame(
        {
            "ds": dates,
            "available_at": dates + pd.to_timedelta(np.arange(24) % 4, "D"),
            "known_at": "2024-10-01",
            "y": np.arange(24) ** 2,
            "tag": np.arange(24) % 3,
        }
    )
    request = {
        1: [
            lt.Lag(1),
            lt.RollingMean(6, min_samples=3),
            lt.ExpandingMean(),
            lt.RollingMin(6),
            lt.RollingQuantile(0.5, 6),
            lt.RollingMean(1),
            lt.ExponentiallyWeightedMean(0.7),
        ],
        2: [lt.RollingMean(6), lt.RollingMax(6), lt.RollingStd(6)],
    }

    def compute(transforms):
        return partitioned_lag_features(
            frame, partition_by=["tag"], lag_transforms=transforms
        ).iloc[:, 2:]

    expected = pd.concat(
        [
            compute({age: [transform]})
            for age, transforms in request.items()
            for transform in transforms
        ],
        axis=1,
    )
    pd.testing.assert_frame_equal(compute(request), expected)
