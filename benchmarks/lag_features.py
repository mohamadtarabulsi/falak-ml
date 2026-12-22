# SPDX-License-Identifier: SUL-1.0
"""Check lag feature parity and time complete panel transformations.

Run from the repository root after installing the forecast extra.
"""

import platform
import statistics
import time

import numpy as np
import pandas as pd

from falak_ml import forecast

_SERIES = 128
_PERIODS = 1024
_REPEATS = 5
_LAGS = (1, 7, 14)
_WINDOWS = (7, 28)


def _panel() -> pd.DataFrame:
    """Return a sorted panel with immediate end-of-day publication."""
    ids = [f"{i:03}" for i in range(_SERIES)]
    dates = pd.date_range("2020-01-01", periods=_PERIODS)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(ids, _PERIODS),
            "ds": np.tile(dates, _SERIES),
            "y": np.random.default_rng(42).normal(size=_SERIES * _PERIODS),
        }
    )


def _reference(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate the same nine features independently for each series."""
    pieces = []
    dates = pd.date_range(frame.ds.min(), periods=_PERIODS + 1)
    for name, group in frame.groupby("unique_id"):
        values = group.set_index("ds").y.reindex(dates)
        past = values.shift()
        features = {"unique_id": name, "ds": dates}
        for offset in _LAGS:
            features[f"lag{offset}"] = values.shift(offset)
        for window in _WINDOWS:
            features[f"rolling_mean_{window}"] = past.rolling(window).mean()
            features[f"rolling_std_{window}"] = past.rolling(window).std()
        features["expanding_mean"] = past.expanding().mean()
        features["ewm_mean"] = past.ewm(alpha=0.3, adjust=False).mean()
        pieces.append(pd.DataFrame(features))
    return pd.concat(pieces, ignore_index=True)


def _features(data: pd.DataFrame, threads: int) -> pd.DataFrame:
    """Include validation, sorting and feature generation in the timing."""
    return forecast.lag_features(
        data,
        lags=_LAGS,
        rolling=_WINDOWS,
        expanding=True,
        ewm=0.3,
        num_threads=threads,
    )


def main() -> None:
    """Warm up, compare all results and print median wall-clock times."""
    frame = _panel()
    print(
        f"Python {platform.python_version()}, NumPy {np.__version__}, "
        f"pandas {pd.__version__}, {_SERIES} series of {_PERIODS} days"
    )
    methods = {
        "pandas per-series loop": lambda: _reference(frame),
        "Falak, one thread": lambda: _features(frame, 1),
        "Falak, two threads": lambda: _features(frame, 2),
    }
    expected = _reference(frame)
    for threads in (1, 2):
        actual = _features(frame, threads)
        pd.testing.assert_frame_equal(expected, actual, atol=1e-11, rtol=1e-9)
        error = (expected.iloc[:, 2:] - actual.iloc[:, 2:]).abs()
        print(
            f"{threads} worker(s), maximum absolute error {error.max().max()}"
        )

    timings = {name: [] for name in methods}
    for _ in range(_REPEATS):
        for name, method in methods.items():
            start = time.perf_counter()
            result = method()
            timings[name].append(time.perf_counter() - start)
            del result
    for name, times in timings.items():
        elapsed = statistics.median(times) * 1000
        print(f"{name}, median of {_REPEATS} calls {elapsed:.2f} ms")


if __name__ == "__main__":
    main()
