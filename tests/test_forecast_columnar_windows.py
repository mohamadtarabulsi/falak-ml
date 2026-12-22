# SPDX-License-Identifier: SUL-1.0
"""Independent checks for per-series, publication-aware feature windows."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import lags

_STATS = ("mean", "std", "min", "max", "sum")


def _reference(values, visible, last, length, period):
    """Look up only labels in the mathematical window on a single series."""
    indices = [last - i * period for i in range(length)]
    if not indices or min(indices) < 0 or not visible[indices].all():
        return [np.nan] * 7
    valid = values[indices]
    return [
        valid.mean(),
        valid.std(ddof=1) if length > 1 else np.nan,
        valid.min(),
        valid.max(),
        valid.sum(),
        *np.quantile(valid, [0.2, 0.7]),
    ]


@pytest.mark.parametrize("offset", [1, 2, 4])
@pytest.mark.parametrize("delay", [False, True])
def test_window_reference(delay, offset):
    """Test both leading padding and per-series out-of-order releases."""
    random = np.random.default_rng(6)
    size = 25
    dates = pd.date_range("2025-01-01", periods=size + 1)
    frame = pd.DataFrame(
        {
            "unique_id": ["z", "a", "b"] * size,
            "ds": dates[:-1].repeat(3),
            "y": random.normal(size=size * 3),
        }
    )
    if delay:
        delays = random.choice([0, 0, 0, 1, 3, 8], len(frame))
        frame["available_at"] = frame.ds + pd.to_timedelta(delays, unit="D")
    actual = lags.lag_features(
        frame,
        lags=(),
        rolling=(3,),
        seasonal=((4, 3),),
        statistics=_STATS,
        quantiles=(0.2, 0.7),
        expanding=True,
        ewm=0.75,
        offset=offset,
        num_threads=3,
    )
    expected = []
    for _, group in frame.groupby("unique_id"):
        times = group["available_at" if delay else "ds"].to_numpy()
        values = group.y.to_numpy()
        for step, date in enumerate(dates):
            visible = times < date
            last = step - offset
            ewm = np.nan
            if last >= 0 and visible[: last + 1].all():
                ewm = values[0]
                for value in values[1 : last + 1]:
                    ewm = 0.75 * value + 0.25 * ewm
            expected.append(
                [
                    *_reference(values, visible, last, 3, 1),
                    *_reference(values, visible, step - offset * 4, 3, 4),
                    *_reference(values, visible, last, last + 1, 1),
                    ewm,
                ]
            )
    np.testing.assert_allclose(actual.iloc[:, 2:], expected, atol=1e-11)


def test_shift_does_not_change_point_lags():
    """An offset of two seasons skips one week on a weekly cycle."""
    data = pd.DataFrame(
        {"ds": pd.date_range("2024-01-01", periods=21), "y": np.arange(21)}
    )
    output = lags.lag_features(
        data,
        lags=[1],
        rolling=(3,),
        seasonal=[(7, 2)],
        statistics=(),
        quantiles=[0.5],
        offset=2,
    )
    assert output.iloc[-1, 2:].tolist() == [20, 18, 3.5]
    assert output.columns.tolist()[2:] == [
        "lag1",
        "rolling_q0.5_3",
        "seasonal_q0.5_7_2",
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"offset": 0},
        {"offset": 2},
        {"seasonal": 2},
        {"seasonal": [(3,)]},
        {"seasonal": [2, 5]},
        {"seasonal": [(3, 1)]},
        {"seasonal": [(1, 3)]},
        {"seasonal": [(4, True)]},
        {"seasonal": [(2, 2), (2, 2)]},
        {"statistics": ["std"]},
        {"expanding": True, "statistics": "std"},
        {"expanding": True, "statistics": []},
        {"expanding": True, "statistics": ("mean", "mean")},
        {"expanding": True, "statistics": ("other",)},
        {"expanding": True, "quantiles": [0.3, 0.3]},
        {"expanding": True, "quantiles": []},
        {"expanding": True, "quantiles": [0.0, 0.5]},
    ],
)
def test_reject_invalid_spec_before_reading_panel(kwargs):
    """Avoid silent omissions and ambiguous feature names."""
    with pytest.raises(ValueError):
        lags.lag_features(None, **kwargs)
