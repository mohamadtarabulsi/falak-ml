# SPDX-License-Identifier: SUL-1.0
"""Train, backtest and forecast with explicit data availability times."""

from falak_ml.forecast._inputs import Alignment, CleanData, clean_data
from falak_ml.forecast._inputs import ComponentTransform
from falak_ml.forecast._inputs import Components, FilterResult
from falak_ml.forecast._inputs import FittedEncoder, FittedPipeline
from falak_ml.forecast._inputs import GapPanel, MIDAS, PanelPipeline
from falak_ml.forecast._inputs import PanelStep, PreparedHistory
from falak_ml.forecast._inputs import SequentialEncoder, SeriesEncoder
from falak_ml.forecast._inputs import StaticEncoder, StepIndex
from falak_ml.forecast._inputs import TimeFeatures, WindowTransform
from falak_ml.forecast._inputs import aggregate, auto_seasonal
from falak_ml.forecast._inputs import calendar_lags, check_features
from falak_ml.forecast._inputs import check_seasonality
from falak_ml.forecast._inputs import component_math, covariate_regression
from falak_ml.forecast._inputs import date_scores, difference_orders, dtw
from falak_ml.forecast._inputs import dtw_distance, event_features
from falak_ml.forecast._inputs import fit_component_transform
from falak_ml.forecast._inputs import fit_kalman_noise, fit_series_encoder
from falak_ml.forecast._inputs import fit_static_encoder, future_frame
from falak_ml.forecast._inputs import gap_summary, gaussian_process_filter
from falak_ml.forecast._inputs import grouped_lag_features
from falak_ml.forecast._inputs import holiday_features, inspect_gaps
from falak_ml.forecast._inputs import itakura_window, join_published
from falak_ml.forecast._inputs import kalman_filter
from falak_ml.forecast._inputs import lag_features, lag_regression
from falak_ml.forecast._inputs import list_datasets, load_dataset
from falak_ml.forecast._inputs import lookup_lag_features
from falak_ml.forecast._inputs import lookup_regression, missing_future
from falak_ml.forecast._inputs import moving_average_filter, prepare_gaps
from falak_ml.forecast._inputs import prepare_history, read_data
from falak_ml.forecast._inputs import read_query, reconcile
from falak_ml.forecast._inputs import reconcile_bounded
from falak_ml.forecast._inputs import reconcile_bounded_samples, resample
from falak_ml.forecast._inputs import seasonal_period, split_gaps
from falak_ml.forecast._inputs import time_features, to_arrow, to_polars
from falak_ml.forecast._inputs import trading_calendar, TradingCalendar
from falak_ml.forecast._inputs import transform, transform_exog
from falak_ml.forecast._inputs import window_transform
from falak_ml.forecast._learners import BoostedRegression, BoostingCV
from falak_ml.forecast._learners import FittedClassification
from falak_ml.forecast._learners import FittedGroupedRegression
from falak_ml.forecast._learners import FittedJointNeural
from falak_ml.forecast._learners import FittedMultivariateClassification
from falak_ml.forecast._learners import FittedNeural, FittedStatsForecast
from falak_ml.forecast._learners import KalmanSystem, LagGroup, MixedRun
from falak_ml.forecast._learners import N4SIDFit, RegressionBacktest
from falak_ml.forecast._learners import StopAtMAE, ThetaFit
from falak_ml.forecast._learners import TrainingOptions
from falak_ml.forecast._learners import aggregate_baseline
from falak_ml.forecast._learners import aggregate_periods, allocate
from falak_ml.forecast._learners import allocate_samples, arima
from falak_ml.forecast._learners import auto_arima, auto_ces, auto_ets
from falak_ml.forecast._learners import auto_mfles, auto_tabular
from falak_ml.forecast._learners import auto_theta, backtest_class_paths
from falak_ml.forecast._learners import backtest_classification
from falak_ml.forecast._learners import (
    backtest_multivariate_classification,
)
from falak_ml.forecast._learners import bats, chronos_model
from falak_ml.forecast._learners import chronos_quantiles
from falak_ml.forecast._learners import classification_scores
from falak_ml.forecast._learners import decomposable, defaults
from falak_ml.forecast._learners import demand_model, distributed_model
from falak_ml.forecast._learners import ets, fit_boosted_cv
from falak_ml.forecast._learners import fit_boosted_regression
from falak_ml.forecast._learners import fit_classification
from falak_ml.forecast._learners import fit_grouped_regression
from falak_ml.forecast._learners import fit_harmonic
from falak_ml.forecast._learners import fit_multivariate_classification
from falak_ml.forecast._learners import fit_n4sid, fit_statsforecast
from falak_ml.forecast._learners import fit_theta, four_theta
from falak_ml.forecast._learners import grouped_backtest, harmonic
from falak_ml.forecast._learners import holt_winters, holt_winters_samples
from falak_ml.forecast._learners import hurdle_model, hurdle_quantiles
from falak_ml.forecast._learners import hurdle_samples, intermittent
from falak_ml.forecast._learners import joint_neural, joint_neural_samples
from falak_ml.forecast._learners import joint_scores, kalman
from falak_ml.forecast._learners import kalman_samples, kernel_npts
from falak_ml.forecast._learners import kernel_npts_samples
from falak_ml.forecast._learners import load_classification
from falak_ml.forecast._learners import load_joint_neural, load_neural
from falak_ml.forecast._learners import mfles, mix_samples, mixed_run
from falak_ml.forecast._learners import n4sid, n4sid_samples
from falak_ml.forecast._learners import negative_binomial_model
from falak_ml.forecast._learners import negative_binomial_quantiles
from falak_ml.forecast._learners import negative_binomial_samples, neural
from falak_ml.forecast._learners import neural_samples, npts, npts_samples
from falak_ml.forecast._learners import patchtstfm_model
from falak_ml.forecast._learners import patchtstfm_quantiles
from falak_ml.forecast._learners import poisson_model, poisson_quantiles
from falak_ml.forecast._learners import poisson_samples, predict_proba
from falak_ml.forecast._learners import prepare, pretrained, prophet
from falak_ml.forecast._learners import prophet_samples, regression
from falak_ml.forecast._learners import regression_backtest
from falak_ml.forecast._learners import run_classification
from falak_ml.forecast._learners import sample_quantiles, sarimax
from falak_ml.forecast._learners import seasonal, select_four_theta
from falak_ml.forecast._learners import state_space_arima
from falak_ml.forecast._learners import state_space_quantiles
from falak_ml.forecast._learners import state_space_samples
from falak_ml.forecast._learners import state_space_varima
from falak_ml.forecast._learners import statistical_model
from falak_ml.forecast._learners import neuralforecast_model
from falak_ml.forecast._learners import neuralforecast_quantiles
from falak_ml.forecast._learners import statsforecast_model
from falak_ml.forecast._learners import statsforecast_quantiles, t0_model
from falak_ml.forecast._learners import t0_quantiles, tabular_models
from falak_ml.forecast._learners import tbats, timesfm3_model
from falak_ml.forecast._learners import timesfm3_quantiles, timesfm_model
from falak_ml.forecast._learners import timesfm_quantiles, tirex2_model
from falak_ml.forecast._learners import tirex2_quantiles, tirex_model
from falak_ml.forecast._learners import tirex_quantiles, toto1_model
from falak_ml.forecast._learners import toto1_quantiles, toto_model
from falak_ml.forecast._learners import toto_quantiles, varima
from falak_ml.forecast._learners import varima_samples, varmax, vecm
from falak_ml.forecast._learners import vecm_quantiles, vecm_samples
from falak_ml.forecast._managed import AutoForecast, AutoResult, BatchSizeTest
from falak_ml.forecast._managed import Blend, Choice
from falak_ml.forecast._managed import FittedRegression, GroupedPanel
from falak_ml.forecast._managed import IncrementalRegression
from falak_ml.forecast._managed import LayeredEnsemble, LayeredQuantiles
from falak_ml.forecast._managed import LeakageWarning
from falak_ml.forecast._managed import LearningRateTest, LivePredictor
from falak_ml.forecast._managed import ModelCapabilities, ONNXForecaster
from falak_ml.forecast._managed import OnlineForecaster, PortfolioResult
from falak_ml.forecast._managed import Predictor, PredictorStore
from falak_ml.forecast._managed import PredictorTuningResult
from falak_ml.forecast._managed import PreparedRegression, Ranking, Run
from falak_ml.forecast._managed import Settings, SignalLimits
from falak_ml.forecast._managed import StaggeredPredictor, StaggeredQuantiles
from falak_ml.forecast._managed import TrainingBudget, TuningResult
from falak_ml.forecast._managed import adapt_predictor, advanced, auto
from falak_ml.forecast._managed import auto_forecast
from falak_ml.forecast._managed import auto_search, backtest
from falak_ml.forecast._managed import backtest_staggered, batch_size_test
from falak_ml.forecast._managed import blend, checkpoint_model
from falak_ml.forecast._managed import compact_predictor, compare
from falak_ml.forecast._managed import export_onnx, finetune_chronos
from falak_ml.forecast._managed import finetune_patchtstfm, finetune_t0
from falak_ml.forecast._managed import finetune_timesfm, finetune_timesfm3
from falak_ml.forecast._managed import finetune_tirex, finetune_tirex2
from falak_ml.forecast._managed import finetune_toto
from falak_ml.forecast._managed import finetune_toto1
from falak_ml.forecast._managed import finetuned_chronos_model
from falak_ml.forecast._managed import finetuned_model
from falak_ml.forecast._managed import file_sha256, finetuned_quantiles
from falak_ml.forecast._managed import fit_online
from falak_ml.forecast._managed import fit_regression, fit_signal_limits
from falak_ml.forecast._managed import forecast_new_items
from falak_ml.forecast._managed import forecast_with_short_items, grid
from falak_ml.forecast._managed import hub_model, incremental_regression
from falak_ml.forecast._managed import layered_ensemble, layered_quantiles
from falak_ml.forecast._managed import learning_rate_test, load_mlflow
from falak_ml.forecast._managed import load_object, load_onnx
from falak_ml.forecast._managed import load_regression, save_object
from falak_ml.forecast._managed import local_fallback, log_mlflow, model
from falak_ml.forecast._managed import model_capabilities, model_names
from falak_ml.forecast._managed import new_item_models, NewItemForecast
from falak_ml.forecast._managed import order_plan, OrderPlan
from falak_ml.forecast._managed import predict, predict_staggered
from falak_ml.forecast._managed import predictor_leaderboard
from falak_ml.forecast._managed import preprocess_regression, rank
from falak_ml.forecast._managed import read_grouped, refit_predictor
from falak_ml.forecast._managed import refresh_predictor, replay_predictor
from falak_ml.forecast._managed import run, run_independent
from falak_ml.forecast._managed import save_regression, search_preset
from falak_ml.forecast._managed import search_preset_names, tune
from falak_ml.forecast._managed import tune_portfolio, tune_predictor
from falak_ml.forecast._measures import AdjustmentLog
from falak_ml.forecast._measures import AfterCosts, AlertReport
from falak_ml.forecast._measures import AnomalyCurves, score_after_costs
from falak_ml.forecast._measures import AnomalyMonitor
from falak_ml.forecast._measures import ClassificationEvaluation
from falak_ml.forecast._measures import ComponentDetector, CusumMonitor
from falak_ml.forecast._measures import Detector, EventAggregator
from falak_ml.forecast._measures import Explanation, FittedAnomalyDetector
from falak_ml.forecast._measures import JointDetector, ModelTrial
from falak_ml.forecast._measures import ResidualDiagnostics
from falak_ml.forecast._measures import ResidualReport, Shapley
from falak_ml.forecast._measures import TrialLog, TrustReport
from falak_ml.forecast._measures import aggregate_alerts, anomalies
from falak_ml.forecast._measures import anomaly_curves, anomaly_scores
from falak_ml.forecast._measures import can_predict, Predictability
from falak_ml.forecast._measures import Change, what_if, WhatIf
from falak_ml.forecast._measures import check_forecasts, ForecastCheck
from falak_ml.forecast._measures import class_decisions, class_report
from falak_ml.forecast._measures import compare_losses, compare_no_change
from falak_ml.forecast._measures import confusion_matrix, NoChangeReport
from falak_ml.forecast._measures import custom_scores, decompose
from falak_ml.forecast._measures import deseasonalize, detect
from falak_ml.forecast._measures import detection_scores, detrend
from falak_ml.forecast._measures import direction_model
from falak_ml.forecast._measures import distribution_diagnostics, evaluate
from falak_ml.forecast._measures import evaluate_alerts
from falak_ml.forecast._measures import evaluate_classification, explain
from falak_ml.forecast._measures import explain_change, ForecastChange
from falak_ml.forecast._measures import fit_anomaly_detector
from falak_ml.forecast._measures import fit_anomaly_monitor
from falak_ml.forecast._measures import fit_component_detector, fit_cusum
from falak_ml.forecast._measures import fit_event_aggregator
from falak_ml.forecast._measures import fit_joint_detector
from falak_ml.forecast._measures import fit_window_detector, granger
from falak_ml.forecast._measures import interval_scores, intervals
from falak_ml.forecast._measures import neural_shap_values, paired_losses
from falak_ml.forecast._measures import plot_anomaly_monitor
from falak_ml.forecast._measures import plot_attention, plot_contributions
from falak_ml.forecast._measures import plot_correlations
from falak_ml.forecast._measures import plot_decomposition, plot_forecast
from falak_ml.forecast._measures import plot_residuals
from falak_ml.forecast._measures import plot_tolerance_curve
from falak_ml.forecast._measures import project_window_scores
from falak_ml.forecast._measures import quantile_risk, rank_correlation
from falak_ml.forecast._measures import RankCorrelation, report
from falak_ml.forecast._measures import residual_diagnostics, residuals
from falak_ml.forecast._measures import rolling_drift, sample_nll
from falak_ml.forecast._measures import score_alerts, scores, shap_values
from falak_ml.forecast._measures import shapley, stationarity
from falak_ml.forecast._measures import tolerance_curve
from falak_ml.forecast._measures import validated_classifier
from falak_ml.forecast._measures import weighted_scores, write_excel
from falak_ml.forecast._parallel import CalibratedPolars
from falak_ml.forecast._parallel import RaySeriesPartitions
from falak_ml.forecast._parallel import partition_ray_series
from falak_ml.forecast._parallel import RayRegressionState
from falak_ml.forecast._parallel import SparkRegressionState
from falak_ml.forecast._parallel import predict_ray_regression
from falak_ml.forecast._parallel import predict_spark_regression
from falak_ml.forecast._parallel import start_ray_regression
from falak_ml.forecast._parallel import start_spark_regression
from falak_ml.forecast._parallel import CategoricalPolars
from falak_ml.forecast._parallel import DistributedSnapshot
from falak_ml.forecast._parallel import FittedDistributed
from falak_ml.forecast._parallel import IncrementalPolars, PolarsBacktest
from falak_ml.forecast._parallel import PolarsBoostingCV, PolarsFitted
from falak_ml.forecast._parallel import PolarsRun, PolarsTuningResult
from falak_ml.forecast._parallel import PolarsWindow, PreparedDistributed
from falak_ml.forecast._parallel import PreparedPolars, RayRidgeState
from falak_ml.forecast._parallel import SparkRidgeState, auto_polars
from falak_ml.forecast._parallel import calibrate_polars
from falak_ml.forecast._parallel import categorical_polars_cv
from falak_ml.forecast._parallel import distributed_backtest
from falak_ml.forecast._parallel import distributed_backtest_frame
from falak_ml.forecast._parallel import fit_categorical_polars
from falak_ml.forecast._parallel import fit_distributed
from falak_ml.forecast._parallel import fit_distributed_frame
from falak_ml.forecast._parallel import fit_distributed_snapshot
from falak_ml.forecast._parallel import fit_polars, fit_polars_boosted_cv
from falak_ml.forecast._parallel import fit_ray_ridge, fit_ray_xgboost
from falak_ml.forecast._parallel import fit_spark_ridge, fit_spark_xgboost
from falak_ml.forecast._parallel import horizon_feature_plan
from falak_ml.forecast._parallel import incremental_polars, lag_options
from falak_ml.forecast._parallel import load_distributed
from falak_ml.forecast._parallel import load_distributed_snapshot
from falak_ml.forecast._parallel import load_polars
from falak_ml.forecast._parallel import partitioned_lag_features
from falak_ml.forecast._parallel import polars_cv, polars_features
from falak_ml.forecast._parallel import polars_run, predict_ray_ridge
from falak_ml.forecast._parallel import predict_spark_ridge
from falak_ml.forecast._parallel import preprocess_distributed
from falak_ml.forecast._parallel import preprocess_polars
from falak_ml.forecast._parallel import preprocess_ray_ridge
from falak_ml.forecast._parallel import preprocess_spark_ridge
from falak_ml.forecast._parallel import ray_backtest, ray_predict, ray_run
from falak_ml.forecast._parallel import save_polars, spark_backtest
from falak_ml.forecast._parallel import spark_predict, spark_run
from falak_ml.forecast._parallel import start_ray_ridge, start_spark_ridge
from falak_ml.forecast._parallel import transform_exog_polars
from falak_ml.forecast._parallel import tune_distributed
from falak_ml.forecast._parallel import tune_distributed_frame
from falak_ml.forecast._parallel import tune_polars
from falak_ml.forecast._probability import AutoQuantiles
from falak_ml.forecast._probability import ClassificationReplay
from falak_ml.forecast._probability import FittedBooster, JointIntervals
from falak_ml.forecast._probability import NeuralDistribution
from falak_ml.forecast._probability import QuantileSelection
from falak_ml.forecast._probability import SimulatedPanel, Stack
from falak_ml.forecast._probability import adjust_covariates
from falak_ml.forecast._probability import aggregate_samples
from falak_ml.forecast._probability import arima_quantiles, arima_samples
from falak_ml.forecast._probability import asymmetric_intervals
from falak_ml.forecast._probability import auto_arima_quantiles
from falak_ml.forecast._probability import auto_arima_samples
from falak_ml.forecast._probability import auto_ces_samples
from falak_ml.forecast._probability import auto_ets_samples
from falak_ml.forecast._probability import auto_quantiles, boosted_joint
from falak_ml.forecast._probability import boosted_quantiles
from falak_ml.forecast._probability import boosted_samples
from falak_ml.forecast._probability import calibrate_classification
from falak_ml.forecast._probability import calibrate_joint_intervals
from falak_ml.forecast._probability import conformalized_quantiles
from falak_ml.forecast._probability import direction_probabilities
from falak_ml.forecast._probability import distribution_scores
from falak_ml.forecast._probability import estimate_density_ratio
from falak_ml.forecast._probability import ets_samples
from falak_ml.forecast._probability import exceedance_probabilities
from falak_ml.forecast._probability import exceedance_scores
from falak_ml.forecast._probability import forest_quantiles
from falak_ml.forecast._probability import forest_samples
from falak_ml.forecast._probability import intermittent_quantiles
from falak_ml.forecast._probability import intermittent_samples
from falak_ml.forecast._probability import interval_diagnostics
from falak_ml.forecast._probability import inventory_plan
from falak_ml.forecast._probability import inventory_scores
from falak_ml.forecast._probability import kernel_npts_quantiles
from falak_ml.forecast._probability import lead_time_orders
from falak_ml.forecast._probability import lead_time_totals
from falak_ml.forecast._probability import marginal_samples
from falak_ml.forecast._probability import neural_distribution
from falak_ml.forecast._probability import neural_quantiles
from falak_ml.forecast._probability import npts_quantiles, paths
from falak_ml.forecast._probability import plot_distribution
from falak_ml.forecast._probability import probabilistic
from falak_ml.forecast._probability import quantile_ensemble
from falak_ml.forecast._probability import quantile_regression
from falak_ml.forecast._probability import recalibrate_quantiles
from falak_ml.forecast._probability import recalibration_scores
from falak_ml.forecast._probability import reconcile_samples
from falak_ml.forecast._probability import replay_classification
from falak_ml.forecast._probability import select_quantiles
from falak_ml.forecast._probability import simulate_panel, stack
from falak_ml.forecast._probability import statsforecast_samples
from falak_ml.forecast._probability import theta_quantiles, theta_samples
from falak_ml.forecast._probability import trajectory_intervals
from falak_ml.forecast._probability import trajectory_scores
from falak_ml.forecast._public import NAMES as __all__
from falak_ml.forecast._seasonal_search import seasonal_search
from falak_ml.forecast.alignment_plots import plot_alignment
from falak_ml.forecast.anomaly_suite import AnomalyScorer, AnomalyReplay
from falak_ml.forecast.anomaly_suite import AnomalySuite
from falak_ml.forecast.anomaly_suite import fit_anomaly_suite
from falak_ml.forecast.baseline_quantiles import baseline_quantiles
from falak_ml.forecast.component_hierarchy import ComponentHierarchy
from falak_ml.forecast.component_pipeline import ComponentPipeline
from falak_ml.forecast.component_pipeline import fit_component_pipeline
from falak_ml.forecast.delayed import DelayedPredictor, fit_delayed
from falak_ml.forecast.distributed_lags import distributed_lag_model
from falak_ml.forecast.distributed_prediction import (
    predict_distributed_frame,
)
from falak_ml.forecast.ett import ETTBenchmark, ett_benchmark
from falak_ml.forecast.explorer import ForecastExplorer, explore_forecast
from falak_ml.forecast.fast_dtw import fast_dtw
from falak_ml.forecast.gaussian_quantiles import gaussian_quantiles
from falak_ml.forecast.historical_shap import historical_shap_values
from falak_ml.forecast.historical_shap import plot_shap_summary
from falak_ml.forecast.joint_classification import (
    FittedJointClassification,
)
from falak_ml.forecast.joint_classification import (
    fit_joint_classification,
)
from falak_ml.forecast.joint_classification import (
    backtest_joint_classification,
)
from falak_ml.forecast.masked_tabular import masked_tabular
from falak_ml.forecast.neural_store import WindowStore, series_windows
from falak_ml.forecast.neural_store import fit_from_store
from falak_ml.forecast.neural_store import predict_from_store
from falak_ml.forecast.ray_lightgbm import fit_ray_lightgbm
from falak_ml.forecast.spark_lightgbm import fit_spark_lightgbm
