# SPDX-License-Identifier: SUL-1.0
"""Release times travel with a frame without being copied."""

import copy
import pickle

import pandas as pd

from falak_ml import forecast


def test_selecting_columns_shares_release_times():
    seen = []

    def model(history, future, *, freq):
        del freq
        times = history.attrs["forecast_releases"]
        seen.append(history[["ds", "y"]].copy().attrs["forecast_releases"])
        assert seen[-1] is times
        assert copy.copy(times) is times
        assert pickle.loads(pickle.dumps(times)) == tuple(times)
        return future.assign(prediction=0.0)

    dates = pd.date_range("2025-01-01", periods=30)
    data = pd.DataFrame(
        {"ds": dates, "y": range(30), "available_at": dates.shift(1)}
    )
    forecast.backtest(data, {"model": model}, horizon=2, windows=2)
    assert len(seen) == 2
