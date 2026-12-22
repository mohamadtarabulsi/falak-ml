# SPDX-License-Identifier: SUL-1.0
"""Check ordinary Dask lag rows against MLForecast's distributed workflow."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.distributed_lags import distributed_lag_model
from falak_ml.forecast.distributed_preprocessing import (
    preprocess_distributed,
)


def test_preprocessing_against_mlforecast():
    """Compare two independent multi-series preparations on the same workers."""
    distributed = pytest.importorskip("distributed")
    dd = pytest.importorskip("dask.dataframe")
    pytest.importorskip("lightgbm.dask")
    ref = pytest.importorskip("mlforecast.distributed.forecast")
    lgb = pytest.importorskip("mlforecast.distributed.models.dask.lgb")
    lt = pytest.importorskip("mlforecast.lag_transforms")
    t = np.arange(72)
    data = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b", "c"], 24),
            "ds": np.tile(pd.date_range("2024-01-01", periods=24), 3),
            "size": np.repeat([2, 3, 5], 24),
            "y": np.cos(t) + t * 0.1,
        }
    )
    source = dd.from_pandas(data, npartitions=4)
    keys = ["unique_id", "ds"]
    names = {
        "static_size": "size",
        "lag1": "lag1",
        "lag3": "lag3",
        "rolling_mean_3": "rolling_mean_lag1_window_size3",
        "expanding_mean": "expanding_mean_lag1",
        "ewm_mean": "exponentially_weighted_mean_lag1_alpha0_25",
        "seasonal_mean_3_2": (
            "seasonal_rolling_mean_lag3_" "season_length3_window_size2"
        ),
        "target": "y",
    }
    with distributed.Client(
        host="127.0.0.1",
        processes=True,
        n_workers=2,
        memory_limit=0,
        threads_per_worker=1,
        dashboard_address=None,
    ) as client:
        ref_model = ref.DistributedMLForecast(
            models=lgb.DaskLGBMForecast(),
            freq="D",
            lags=[1, 3],
            num_partitions=2,
            lag_transforms={
                1: [
                    lt.RollingMean(3),
                    lt.ExpandingMean(),
                    lt.ExponentiallyWeightedMean(0.25),
                ],
                3: [lt.SeasonalRollingMean(3, 2)],
            },
        )
        expected = (
            ref_model.preprocess(source, static_features=["size"])
            .compute()
            .sort_values(keys)
        )
        model = distributed_lag_model(
            client,
            lags=(1, 3),
            rolling=(3,),
            expanding=True,
            ewm=0.25,
            seasonal=((3, 2),),
            calendar=False,
        )
        with preprocess_distributed(
            source, model, horizon=1, static=["size"]
        ) as prepared:
            actual = prepared.to_frame().compute().sort_values(keys)
    assert len(actual) == 54
    pd.testing.assert_frame_equal(
        actual[keys].reset_index(drop=True),
        expected[keys].reset_index(drop=True),
        check_dtype=False,
    )
    for ours, theirs in names.items():
        np.testing.assert_allclose(actual[ours], expected[theirs], atol=1e-10)
