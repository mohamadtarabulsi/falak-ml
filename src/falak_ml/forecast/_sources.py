# SPDX-License-Identifier: SUL-1.0
"""Lists the public names of the forecasting package by their modules.

A module loads when one of its names is first used. Loading all of them would
take longer than many small forecasts.
"""

MODULES = {
    "_auto_search": "auto_search",
    "_balanced": "Ranking",
    "_choice": "Choice",
    "_component_math": "component_math",
    "_frequencies": "trading_calendar TradingCalendar",
    "_input_leaks": "LeakageWarning",
    "_remote": "file_sha256",
    "_seasonal_search": "seasonal_search",
    "adapt": "finetune_chronos finetuned_chronos_model",
    "adjustments": "AdjustmentLog",
    "after_costs": "AfterCosts score_after_costs",
    "aggregate_baseline": "aggregate_baseline",
    "alert_evaluation": "AlertReport evaluate_alerts",
    "alerts": "aggregate_alerts score_alerts",
    "alignment_plots": "plot_alignment",
    "allocate": "allocate allocate_samples",
    "anomalies": "anomalies",
    "anomaly": "anomaly_scores fit_anomaly_detector FittedAnomalyDetector",
    "anomaly_plots": "plot_anomaly_monitor",
    "anomaly_scoring": "anomaly_curves AnomalyCurves sample_nll",
    "anomaly_suite": (
        "AnomalyReplay AnomalyScorer AnomalySuite fit_anomaly_suite"
    ),
    "arima": "arima auto_arima",
    "arima_distribution": (
        "arima_quantiles arima_samples auto_arima_quantiles "
        "auto_arima_samples"
    ),
    "asymmetric": "asymmetric_intervals interval_diagnostics",
    "attention_plots": "plot_attention",
    "auto_quantiles": "auto_quantiles AutoQuantiles",
    "automatic": "auto_forecast AutoForecast",
    "autopilot": "advanced auto AutoResult",
    "baseline_quantiles": "baseline_quantiles",
    "baselines": "defaults seasonal",
    "batch_size": "batch_size_test BatchSizeTest",
    "blends": "Blend blend",
    "boosted_distribution": (
        "boosted_joint boosted_quantiles boosted_samples FittedBooster"
    ),
    "boosting": "BoostedRegression fit_boosted_regression",
    "boosting_cv": "BoostingCV fit_boosted_cv",
    "bounded": "reconcile_bounded reconcile_bounded_samples",
    "calendar_lags": "calendar_lags seasonal_period",
    "calibration_metrics": "distribution_diagnostics quantile_risk",
    "can_predict": "can_predict Predictability",
    "capabilities": "model_capabilities ModelCapabilities",
    "catalog": "model model_names",
    "checkpoints": "checkpoint_model",
    "chronos": "chronos_model chronos_quantiles",
    "classical": "bats prophet prophet_samples tbats",
    "classification": (
        "backtest_classification classification_scores predict_proba "
        "run_classification"
    ),
    "classification_calibration": (
        "calibrate_classification ClassificationReplay replay_classification"
    ),
    "classification_evaluation": (
        "class_decisions ClassificationEvaluation evaluate_classification"
    ),
    "classifier_validation": "validated_classifier",
    "cleaning": "clean_data CleanData",
    "columnar": "polars_features",
    "compare": "compare",
    "component_detector": "ComponentDetector fit_component_detector",
    "component_hierarchy": "ComponentHierarchy",
    "component_pipeline": "ComponentPipeline fit_component_pipeline",
    "component_transform": "ComponentTransform fit_component_transform",
    "components": "Components",
    "confusion": "class_report confusion_matrix",
    "contribution_plots": "plot_contributions",
    "count_regression": "poisson_model poisson_quantiles poisson_samples",
    "covariate_adjustment": "adjust_covariates",
    "covariate_lags": "covariate_regression",
    "cqr": "conformalized_quantiles",
    "custom_scores": "custom_scores",
    "cusum": "CusumMonitor fit_cusum",
    "data": "read_data read_query to_arrow to_polars",
    "datasets": "list_datasets load_dataset",
    "dates": "date_scores",
    "decomposable": "decomposable",
    "delayed": "DelayedPredictor fit_delayed",
    "demand": "demand_model",
    "density_ratio": "estimate_density_ratio",
    "detection": "detect detection_scores Detector",
    "diagnostic_plots": "plot_correlations plot_decomposition plot_residuals",
    "diagnostics": "decompose deseasonalize detrend granger stationarity",
    "differencing": "difference_orders",
    "direction": "direction_model",
    "distributed": "fit_distributed FittedDistributed load_distributed",
    "distributed_cv": "distributed_backtest",
    "distributed_frame": "fit_distributed_frame",
    "distributed_frame_cv": "distributed_backtest_frame",
    "distributed_frame_tuning": "tune_distributed_frame",
    "distributed_lags": "distributed_lag_model",
    "distributed_prediction": "predict_distributed_frame",
    "distributed_preprocessing": "PreparedDistributed preprocess_distributed",
    "distributed_snapshot": (
        "DistributedSnapshot fit_distributed_snapshot "
        "load_distributed_snapshot"
    ),
    "distributed_tuning": "tune_distributed",
    "distribution": "direction_probabilities distribution_scores",
    "distribution_plots": "plot_distribution",
    "dtw": "Alignment dtw dtw_distance itakura_window",
    "encoders": "FittedEncoder SequentialEncoder",
    "error_correction": "vecm vecm_quantiles vecm_samples",
    "error_diagnostics": "residual_diagnostics ResidualDiagnostics",
    "ett": "ett_benchmark ETTBenchmark",
    "evaluation": "evaluate",
    "events": "event_features holiday_features",
    "exceedance": "exceedance_probabilities exceedance_scores",
    "excel": "write_excel",
    "exogenous": "transform_exog",
    "explain": "explain Explanation",
    "explorer": "explore_forecast ForecastExplorer",
    "fast_dtw": "fast_dtw",
    "feature_check": "check_features",
    "filtering": (
        "FilterResult fit_kalman_noise gaussian_process_filter kalman_filter "
        "moving_average_filter"
    ),
    "fitted": (
        "fit_regression FittedRegression PreparedRegression "
        "preprocess_regression"
    ),
    "fitted_classification": (
        "backtest_class_paths fit_classification FittedClassification "
        "load_classification"
    ),
    "forest_distribution": "forest_quantiles forest_samples",
    "four_theta": "four_theta",
    "future": "future_frame missing_future",
    "gaps": "GapPanel inspect_gaps prepare_gaps",
    "gaussian_quantiles": "gaussian_quantiles",
    "grouped_panel": "GroupedPanel read_grouped",
    "grouped_regression": (
        "fit_grouped_regression FittedGroupedRegression grouped_backtest "
        "LagGroup"
    ),
    "harmonic": "fit_harmonic harmonic",
    "hierarchy": "aggregate reconcile",
    "historical_errors": "ResidualReport residuals",
    "historical_shap": "historical_shap_values plot_shap_summary",
    "history": "prepare_history PreparedHistory",
    "hub": "hub_model",
    "hurdle": "hurdle_model hurdle_quantiles hurdle_samples",
    "incidents": (
        "EventAggregator fit_event_aggregator fit_joint_detector "
        "JointDetector"
    ),
    "independent": "run_independent",
    "intermittent": "intermittent",
    "intermittent_intervals": "intermittent_quantiles",
    "intermittent_paths": "intermittent_samples",
    "inventory": "inventory_plan inventory_scores",
    "joint": "joint_scores mix_samples sample_quantiles",
    "joint_classification": (
        "backtest_joint_classification fit_joint_classification "
        "FittedJointClassification"
    ),
    "joint_intervals": "calibrate_joint_intervals JointIntervals",
    "joint_neural": (
        "FittedJointNeural joint_neural joint_neural_samples "
        "load_joint_neural"
    ),
    "kalman": "kalman kalman_samples KalmanSystem",
    "kernel_npts": "kernel_npts kernel_npts_samples",
    "lag_group": "grouped_lag_features",
    "lags": "lag_features",
    "layered": "layered_quantiles LayeredQuantiles",
    "layered_points": "layered_ensemble LayeredEnsemble",
    "lead_time": "lead_time_orders lead_time_totals",
    "learning_rate": "learning_rate_test LearningRateTest",
    "limits": "fit_signal_limits SignalLimits",
    "live_predictor": "LivePredictor",
    "local_fallback": "local_fallback",
    "lookup": "lookup_lag_features lookup_regression",
    "loss_tests": "compare_losses paired_losses",
    "marginal_sampling": "marginal_samples statsforecast_samples",
    "masked_tabular": "masked_tabular",
    "mfles": "auto_mfles mfles",
    "midas": "MIDAS",
    "mixed": "aggregate_periods mixed_run MixedRun",
    "mlflow": "load_mlflow log_mlflow",
    "model_trial": "ModelTrial",
    "monitor": "AnomalyMonitor fit_anomaly_monitor fit_window_detector",
    "multivariate_classification": (
        "backtest_multivariate_classification fit_multivariate_classification "
        "FittedMultivariateClassification"
    ),
    "n4sid": "fit_n4sid n4sid n4sid_samples N4SIDFit",
    "negative_binomial": (
        "negative_binomial_model negative_binomial_quantiles "
        "negative_binomial_samples"
    ),
    "neural": "FittedNeural load_neural neural neural_samples",
    "neural_distribution": "neural_distribution NeuralDistribution",
    "neural_outputs": "neural_quantiles",
    "neural_shap": "neural_shap_values",
    "neural_store": (
        "fit_from_store predict_from_store series_windows WindowStore"
    ),
    "neural_training": "StopAtMAE TrainingOptions",
    "neuralforecast_models": "neuralforecast_model neuralforecast_quantiles",
    "new_items": "forecast_new_items new_item_models NewItemForecast",
    "no_change": "compare_no_change NoChangeReport",
    "npts": "npts npts_samples",
    "npts_quantiles": "kernel_npts_quantiles npts_quantiles",
    "objects": "load_object save_object",
    "online": "fit_online OnlineForecaster",
    "onnx": "export_onnx load_onnx ONNXForecaster",
    "orders": "order_plan OrderPlan",
    "panel": "prepare",
    "partial_updates": "incremental_regression IncrementalRegression",
    "partitioned": "partitioned_lag_features",
    "past_forecasts": "check_forecasts ForecastCheck",
    "patchtstfm": "patchtstfm_model patchtstfm_quantiles",
    "paths": "paths",
    "persistence": "load_regression save_regression",
    "pipeline": "FittedPipeline PanelPipeline PanelStep",
    "plots": "plot_forecast",
    "polars_auto": "auto_polars",
    "polars_boosting": "fit_polars_boosted_cv PolarsBoostingCV",
    "polars_calibration": "calibrate_polars CalibratedPolars",
    "polars_categories": (
        "categorical_polars_cv CategoricalPolars fit_categorical_polars"
    ),
    "polars_cv": "polars_cv PolarsBacktest",
    "polars_exogenous": "transform_exog_polars",
    "polars_fit": "fit_polars",
    "polars_partial": "incremental_polars IncrementalPolars",
    "polars_persistence": "load_polars save_polars",
    "polars_preprocess": "PreparedPolars preprocess_polars",
    "polars_run": "polars_run PolarsFitted PolarsRun",
    "polars_tuning": "PolarsTuningResult tune_polars",
    "polars_windows": "PolarsWindow",
    "pooled": "distributed_model",
    "pooled_lags": "lag_regression",
    "portable_lags": "horizon_feature_plan lag_options",
    "predictor": "Predictor",
    "predictor_adapt": "adapt_predictor",
    "predictor_compact": "compact_predictor",
    "predictor_portfolio": "PortfolioResult tune_portfolio",
    "predictor_refit": "refit_predictor",
    "predictor_refresh": "refresh_predictor",
    "predictor_replay": "predictor_leaderboard replay_predictor",
    "predictor_store": "PredictorStore",
    "predictor_tuning": "PredictorTuningResult tune_predictor",
    "pretrained": "pretrained",
    "probabilistic": "probabilistic quantile_regression",
    "published": "join_published",
    "quantile_selection": "QuantileSelection select_quantiles",
    "rank_correlations": "rank_correlation RankCorrelation",
    "ranking": "rank",
    "ray_exec": "ray_backtest ray_predict ray_run",
    "ray_lightgbm": "fit_ray_lightgbm",
    "ray_partitions": "partition_ray_series RaySeriesPartitions",
    "ray_pooled": "fit_ray_ridge predict_ray_ridge preprocess_ray_ridge",
    "ray_stream": (
        "RayRegressionState RayRidgeState start_ray_regression "
        "start_ray_ridge"
    ),
    "ray_xgboost": "fit_ray_xgboost",
    "recalibration": "recalibrate_quantiles recalibration_scores",
    "refine": (
        "finetune_patchtstfm finetune_t0 finetune_timesfm finetune_timesfm3 "
        "finetune_tirex finetune_tirex2 finetune_toto finetune_toto1 "
        "finetuned_model finetuned_quantiles"
    ),
    "regression": "regression",
    "regression_cv": "regression_backtest RegressionBacktest",
    "report": "report",
    "resampling": "resample",
    "rolling_drift": "rolling_drift",
    "runner": "backtest predict Run run",
    "sample_hierarchy": "aggregate_samples reconcile_samples",
    "scoring": "intervals scores",
    "search_presets": "search_preset search_preset_names",
    "seasonality": "auto_seasonal check_seasonality",
    "segments": "gap_summary split_gaps",
    "series_encoders": "fit_series_encoder SeriesEncoder",
    "settings": "Settings",
    "shap_values": "shap_values",
    "shapley": "Shapley shapley",
    "short_items": "forecast_with_short_items",
    "simulation": "simulate_panel SimulatedPanel",
    "smoothing": "auto_ces auto_ets ets",
    "smoothing_distribution": "auto_ces_samples auto_ets_samples ets_samples",
    "spark": "spark_backtest spark_predict spark_run",
    "spark_lightgbm": "fit_spark_lightgbm",
    "spark_pooled": (
        "fit_spark_ridge predict_spark_ridge preprocess_spark_ridge"
    ),
    "spark_stream": (
        "SparkRegressionState SparkRidgeState start_spark_regression "
        "start_spark_ridge"
    ),
    "spark_xgboost": "fit_spark_xgboost",
    "stack": "quantile_ensemble Stack stack",
    "staggered": "backtest_staggered predict_staggered",
    "staggered_predictor": "StaggeredPredictor",
    "staggered_quantiles": "StaggeredQuantiles",
    "state_space": (
        "sarimax state_space_arima state_space_quantiles state_space_samples "
        "state_space_varima varmax"
    ),
    "static": "fit_static_encoder StaticEncoder",
    "statistical": "statistical_model",
    "statsforecast_fit": "fit_statsforecast FittedStatsForecast",
    "statsforecast_models": "statsforecast_model statsforecast_quantiles",
    "step_index": "StepIndex",
    "strategy": "check_strategy StrategyCheck",
    "t0": "t0_model t0_quantiles",
    "tabular": "auto_tabular tabular_models",
    "theta": "auto_theta fit_theta ThetaFit",
    "theta_distribution": "theta_quantiles theta_samples",
    "theta_selection": "select_four_theta",
    "time_features": "time_features TimeFeatures",
    "timesfm": "timesfm_model timesfm_quantiles",
    "timesfm3": "timesfm3_model timesfm3_quantiles",
    "tirex": "tirex2_model tirex2_quantiles tirex_model tirex_quantiles",
    "tolerance": "plot_tolerance_curve tolerance_curve",
    "toto": "toto_model toto_quantiles",
    "toto1": "toto1_model toto1_quantiles",
    "training_budget": "TrainingBudget",
    "trajectory": "trajectory_intervals trajectory_scores",
    "transforms": "transform",
    "trial_log": "TrialLog",
    "trust": "TrustReport",
    "tuning": "grid tune TuningResult",
    "unusual_dates": "UnusualDates unusual_dates",
    "vector": "varima varima_samples",
    "weighted": "weighted_scores",
    "what_if": "Change what_if WhatIf",
    "why_changed": "explain_change ForecastChange",
    "window": "window_transform WindowTransform",
    "window_scores": "project_window_scores",
    "winter": "holt_winters holt_winters_samples",
    "wis": "interval_scores",
    "worker_regression": "predict_ray_regression predict_spark_regression",
}
