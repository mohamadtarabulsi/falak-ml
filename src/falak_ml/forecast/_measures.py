# SPDX-License-Identifier: SUL-1.0
"""Evaluation, diagnostics and explanations."""

from falak_ml.forecast.adjustments import AdjustmentLog
from falak_ml.forecast.after_costs import AfterCosts, score_after_costs
from falak_ml.forecast.alert_evaluation import AlertReport
from falak_ml.forecast.alert_evaluation import evaluate_alerts
from falak_ml.forecast.alerts import aggregate_alerts, score_alerts
from falak_ml.forecast.anomalies import anomalies
from falak_ml.forecast.anomaly import FittedAnomalyDetector
from falak_ml.forecast.anomaly import fit_anomaly_detector, anomaly_scores
from falak_ml.forecast.anomaly_plots import plot_anomaly_monitor
from falak_ml.forecast.anomaly_scoring import AnomalyCurves
from falak_ml.forecast.anomaly_scoring import anomaly_curves, sample_nll
from falak_ml.forecast.attention_plots import plot_attention
from falak_ml.forecast.calibration_metrics import distribution_diagnostics
from falak_ml.forecast.calibration_metrics import quantile_risk
from falak_ml.forecast.can_predict import can_predict, Predictability
from falak_ml.forecast.classification_evaluation import (
    ClassificationEvaluation,
)
from falak_ml.forecast.classification_evaluation import (
    evaluate_classification,
)
from falak_ml.forecast.classification_evaluation import class_decisions
from falak_ml.forecast.classifier_validation import validated_classifier
from falak_ml.forecast.component_detector import ComponentDetector
from falak_ml.forecast.component_detector import fit_component_detector
from falak_ml.forecast.confusion import class_report, confusion_matrix
from falak_ml.forecast.contribution_plots import plot_contributions
from falak_ml.forecast.custom_scores import custom_scores
from falak_ml.forecast.cusum import CusumMonitor, fit_cusum
from falak_ml.forecast.detection import Detector, detect, detection_scores
from falak_ml.forecast.diagnostic_plots import plot_decomposition
from falak_ml.forecast.diagnostic_plots import plot_correlations
from falak_ml.forecast.diagnostic_plots import plot_residuals
from falak_ml.forecast.diagnostics import decompose, detrend
from falak_ml.forecast.diagnostics import deseasonalize, stationarity
from falak_ml.forecast.diagnostics import granger
from falak_ml.forecast.direction import direction_model
from falak_ml.forecast.error_diagnostics import ResidualDiagnostics
from falak_ml.forecast.error_diagnostics import residual_diagnostics
from falak_ml.forecast.evaluation import evaluate
from falak_ml.forecast.excel import write_excel
from falak_ml.forecast.explain import Explanation, explain
from falak_ml.forecast.historical_errors import ResidualReport, residuals
from falak_ml.forecast.incidents import JointDetector, fit_joint_detector
from falak_ml.forecast.incidents import EventAggregator
from falak_ml.forecast.incidents import fit_event_aggregator
from falak_ml.forecast.loss_tests import compare_losses, paired_losses
from falak_ml.forecast.model_trial import ModelTrial
from falak_ml.forecast.monitor import AnomalyMonitor, fit_anomaly_monitor
from falak_ml.forecast.monitor import fit_window_detector
from falak_ml.forecast.neural_shap import neural_shap_values
from falak_ml.forecast.no_change import compare_no_change
from falak_ml.forecast.no_change import NoChangeReport
from falak_ml.forecast.past_forecasts import check_forecasts, ForecastCheck
from falak_ml.forecast.trust import TrustReport
from falak_ml.forecast.rank_correlations import rank_correlation
from falak_ml.forecast.rank_correlations import RankCorrelation
from falak_ml.forecast.plots import plot_forecast
from falak_ml.forecast.report import report
from falak_ml.forecast.rolling_drift import rolling_drift
from falak_ml.forecast.scoring import intervals, scores
from falak_ml.forecast.shap_values import shap_values
from falak_ml.forecast.shapley import Shapley, shapley
from falak_ml.forecast.tolerance import tolerance_curve
from falak_ml.forecast.tolerance import plot_tolerance_curve
from falak_ml.forecast.strategy import check_strategy, StrategyCheck
from falak_ml.forecast.trial_log import TrialLog
from falak_ml.forecast.weighted import weighted_scores
from falak_ml.forecast.window_scores import project_window_scores
from falak_ml.forecast.wis import interval_scores
from falak_ml.forecast.unusual_dates import unusual_dates, UnusualDates
from falak_ml.forecast.what_if import Change, what_if, WhatIf
from falak_ml.forecast.why_changed import explain_change, ForecastChange

__all__ = [
    "AdjustmentLog",
    "AfterCosts",
    "AlertReport",
    "AnomalyCurves",
    "AnomalyMonitor",
    "Change",
    "ClassificationEvaluation",
    "ComponentDetector",
    "CusumMonitor",
    "Detector",
    "EventAggregator",
    "Explanation",
    "FittedAnomalyDetector",
    "ForecastChange",
    "ForecastCheck",
    "JointDetector",
    "ModelTrial",
    "NoChangeReport",
    "Predictability",
    "RankCorrelation",
    "ResidualDiagnostics",
    "ResidualReport",
    "Shapley",
    "StrategyCheck",
    "TrialLog",
    "TrustReport",
    "UnusualDates",
    "WhatIf",
    "aggregate_alerts",
    "anomalies",
    "anomaly_curves",
    "anomaly_scores",
    "can_predict",
    "check_forecasts",
    "check_strategy",
    "class_decisions",
    "class_report",
    "compare_losses",
    "compare_no_change",
    "confusion_matrix",
    "custom_scores",
    "decompose",
    "deseasonalize",
    "detect",
    "detection_scores",
    "detrend",
    "direction_model",
    "distribution_diagnostics",
    "evaluate",
    "evaluate_alerts",
    "evaluate_classification",
    "explain",
    "explain_change",
    "fit_anomaly_detector",
    "fit_anomaly_monitor",
    "fit_component_detector",
    "fit_cusum",
    "fit_event_aggregator",
    "fit_joint_detector",
    "fit_window_detector",
    "granger",
    "interval_scores",
    "intervals",
    "neural_shap_values",
    "paired_losses",
    "plot_anomaly_monitor",
    "plot_attention",
    "plot_contributions",
    "plot_correlations",
    "plot_decomposition",
    "plot_forecast",
    "plot_residuals",
    "plot_tolerance_curve",
    "project_window_scores",
    "quantile_risk",
    "rank_correlation",
    "report",
    "residual_diagnostics",
    "residuals",
    "rolling_drift",
    "sample_nll",
    "score_after_costs",
    "score_alerts",
    "scores",
    "shap_values",
    "shapley",
    "stationarity",
    "tolerance_curve",
    "unusual_dates",
    "validated_classifier",
    "weighted_scores",
    "what_if",
    "write_excel",
]
