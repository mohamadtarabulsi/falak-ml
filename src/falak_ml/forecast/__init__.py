# SPDX-License-Identifier: SUL-1.0
"""Train, backtest and forecast with explicit data availability times."""

import typing

from falak_ml import _installed
from falak_ml import _lazy_names
from falak_ml.forecast import _sources

if typing.TYPE_CHECKING:
    # Tools that read this file without running it find the names here.
    # pylint: disable=wildcard-import
    from falak_ml.forecast._inputs import *
    from falak_ml.forecast._learners import *
    from falak_ml.forecast._managed import *
    from falak_ml.forecast._measures import *
    from falak_ml.forecast._parallel import *
    from falak_ml.forecast._probability import *
    from falak_ml.forecast._seasonal_search import seasonal_search
    from falak_ml.forecast.alignment_plots import plot_alignment
    from falak_ml.forecast.anomaly_suite import AnomalyReplay
    from falak_ml.forecast.anomaly_suite import AnomalyScorer
    from falak_ml.forecast.anomaly_suite import AnomalySuite
    from falak_ml.forecast.anomaly_suite import fit_anomaly_suite
    from falak_ml.forecast.baseline_quantiles import baseline_quantiles
    from falak_ml.forecast.component_hierarchy import ComponentHierarchy
    from falak_ml.forecast.component_pipeline import ComponentPipeline
    from falak_ml.forecast.component_pipeline import fit_component_pipeline
    from falak_ml.forecast.delayed import DelayedPredictor
    from falak_ml.forecast.delayed import fit_delayed
    from falak_ml.forecast.distributed_lags import distributed_lag_model
    from falak_ml.forecast.distributed_prediction import (
        predict_distributed_frame,
    )
    from falak_ml.forecast.ett import ETTBenchmark
    from falak_ml.forecast.ett import ett_benchmark
    from falak_ml.forecast.explorer import ForecastExplorer
    from falak_ml.forecast.explorer import explore_forecast
    from falak_ml.forecast.fast_dtw import fast_dtw
    from falak_ml.forecast.gaussian_quantiles import gaussian_quantiles
    from falak_ml.forecast.historical_shap import historical_shap_values
    from falak_ml.forecast.historical_shap import plot_shap_summary
    from falak_ml.forecast.joint_classification import FittedJointClassification
    from falak_ml.forecast.joint_classification import (
        backtest_joint_classification,
    )
    from falak_ml.forecast.joint_classification import fit_joint_classification
    from falak_ml.forecast.masked_tabular import masked_tabular
    from falak_ml.forecast.neural_store import WindowStore
    from falak_ml.forecast.neural_store import fit_from_store
    from falak_ml.forecast.neural_store import predict_from_store
    from falak_ml.forecast.neural_store import series_windows
    from falak_ml.forecast.ray_lightgbm import fit_ray_lightgbm
    from falak_ml.forecast.spark_lightgbm import fit_spark_lightgbm

__all__ = _lazy_names.attach(__name__, _sources.MODULES)
