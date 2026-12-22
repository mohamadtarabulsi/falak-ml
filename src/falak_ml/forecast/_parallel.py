# SPDX-License-Identifier: SUL-1.0
"""Columnar and distributed forecasting."""

from falak_ml.forecast.columnar import polars_features
from falak_ml.forecast.distributed import fit_distributed
from falak_ml.forecast.distributed import load_distributed
from falak_ml.forecast.distributed import FittedDistributed
from falak_ml.forecast.distributed_cv import distributed_backtest
from falak_ml.forecast.distributed_frame import fit_distributed_frame
from falak_ml.forecast.distributed_frame_cv import (
    distributed_backtest_frame,
)
from falak_ml.forecast.distributed_frame_tuning import (
    tune_distributed_frame,
)
from falak_ml.forecast.distributed_preprocessing import (
    PreparedDistributed,
)
from falak_ml.forecast.distributed_preprocessing import (
    preprocess_distributed,
)
from falak_ml.forecast.distributed_snapshot import DistributedSnapshot
from falak_ml.forecast.distributed_snapshot import (
    fit_distributed_snapshot,
)
from falak_ml.forecast.distributed_snapshot import (
    load_distributed_snapshot,
)
from falak_ml.forecast.distributed_tuning import tune_distributed
from falak_ml.forecast.partitioned import partitioned_lag_features
from falak_ml.forecast.polars_auto import auto_polars
from falak_ml.forecast.polars_boosting import PolarsBoostingCV
from falak_ml.forecast.polars_boosting import fit_polars_boosted_cv
from falak_ml.forecast.polars_calibration import CalibratedPolars
from falak_ml.forecast.polars_calibration import calibrate_polars
from falak_ml.forecast.polars_categories import CategoricalPolars
from falak_ml.forecast.polars_categories import fit_categorical_polars
from falak_ml.forecast.polars_categories import categorical_polars_cv
from falak_ml.forecast.polars_cv import polars_cv, PolarsBacktest
from falak_ml.forecast.polars_exogenous import transform_exog_polars
from falak_ml.forecast.polars_fit import fit_polars
from falak_ml.forecast.polars_partial import IncrementalPolars
from falak_ml.forecast.polars_partial import incremental_polars
from falak_ml.forecast.polars_persistence import load_polars, save_polars
from falak_ml.forecast.polars_preprocess import PreparedPolars
from falak_ml.forecast.polars_preprocess import preprocess_polars
from falak_ml.forecast.polars_run import PolarsFitted, PolarsRun
from falak_ml.forecast.polars_run import polars_run
from falak_ml.forecast.polars_tuning import tune_polars
from falak_ml.forecast.polars_tuning import PolarsTuningResult
from falak_ml.forecast.polars_windows import PolarsWindow
from falak_ml.forecast.portable_lags import horizon_feature_plan
from falak_ml.forecast.portable_lags import lag_options
from falak_ml.forecast.ray_exec import ray_backtest, ray_predict, ray_run
from falak_ml.forecast.ray_partitions import RaySeriesPartitions
from falak_ml.forecast.ray_partitions import partition_ray_series
from falak_ml.forecast.ray_pooled import fit_ray_ridge, predict_ray_ridge
from falak_ml.forecast.ray_pooled import preprocess_ray_ridge
from falak_ml.forecast.ray_stream import start_ray_ridge, RayRidgeState
from falak_ml.forecast.ray_xgboost import fit_ray_xgboost
from falak_ml.forecast.spark import spark_backtest, spark_predict
from falak_ml.forecast.spark import spark_run
from falak_ml.forecast.spark_pooled import fit_spark_ridge
from falak_ml.forecast.spark_pooled import predict_spark_ridge
from falak_ml.forecast.spark_pooled import preprocess_spark_ridge
from falak_ml.forecast.spark_stream import start_spark_ridge
from falak_ml.forecast.spark_stream import SparkRidgeState
from falak_ml.forecast.spark_xgboost import fit_spark_xgboost

from falak_ml.forecast.ray_stream import RayRegressionState
from falak_ml.forecast.spark_stream import SparkRegressionState
from falak_ml.forecast.worker_regression import predict_ray_regression
from falak_ml.forecast.worker_regression import predict_spark_regression
from falak_ml.forecast.ray_stream import start_ray_regression
from falak_ml.forecast.spark_stream import start_spark_regression

__all__ = [
    "RayRegressionState",
    "SparkRegressionState",
    "predict_ray_regression",
    "predict_spark_regression",
    "start_ray_regression",
    "start_spark_regression",
    "CalibratedPolars",
    "CategoricalPolars",
    "DistributedSnapshot",
    "FittedDistributed",
    "IncrementalPolars",
    "PolarsBacktest",
    "PolarsBoostingCV",
    "PolarsFitted",
    "PolarsRun",
    "PolarsTuningResult",
    "PolarsWindow",
    "PreparedDistributed",
    "PreparedPolars",
    "RayRidgeState",
    "RaySeriesPartitions",
    "SparkRidgeState",
    "auto_polars",
    "calibrate_polars",
    "categorical_polars_cv",
    "distributed_backtest",
    "distributed_backtest_frame",
    "fit_categorical_polars",
    "fit_distributed",
    "fit_distributed_frame",
    "fit_distributed_snapshot",
    "fit_polars",
    "fit_polars_boosted_cv",
    "fit_ray_ridge",
    "fit_ray_xgboost",
    "fit_spark_ridge",
    "fit_spark_xgboost",
    "horizon_feature_plan",
    "incremental_polars",
    "lag_options",
    "load_distributed",
    "load_distributed_snapshot",
    "load_polars",
    "partition_ray_series",
    "partitioned_lag_features",
    "polars_cv",
    "polars_features",
    "polars_run",
    "predict_ray_ridge",
    "predict_spark_ridge",
    "preprocess_distributed",
    "preprocess_polars",
    "preprocess_ray_ridge",
    "preprocess_spark_ridge",
    "ray_backtest",
    "ray_predict",
    "ray_run",
    "save_polars",
    "spark_backtest",
    "spark_predict",
    "spark_run",
    "start_ray_ridge",
    "start_spark_ridge",
    "transform_exog_polars",
    "tune_distributed",
    "tune_distributed_frame",
    "tune_polars",
]
