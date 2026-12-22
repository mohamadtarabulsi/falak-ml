# SPDX-License-Identifier: SUL-1.0
"""Models, estimation and fitting."""

from falak_ml.forecast.aggregate_baseline import aggregate_baseline
from falak_ml.forecast.allocate import allocate, allocate_samples
from falak_ml.forecast.arima import arima, auto_arima
from falak_ml.forecast.baselines import defaults, seasonal
from falak_ml.forecast.boosting import BoostedRegression
from falak_ml.forecast.boosting import fit_boosted_regression
from falak_ml.forecast.boosting_cv import BoostingCV, fit_boosted_cv
from falak_ml.forecast.chronos import chronos_model, chronos_quantiles
from falak_ml.forecast.classical import prophet, bats, tbats
from falak_ml.forecast.classical import prophet_samples
from falak_ml.forecast.classification import run_classification
from falak_ml.forecast.classification import backtest_classification
from falak_ml.forecast.classification import predict_proba
from falak_ml.forecast.classification import classification_scores
from falak_ml.forecast.count_regression import poisson_model
from falak_ml.forecast.count_regression import poisson_quantiles
from falak_ml.forecast.count_regression import poisson_samples
from falak_ml.forecast.decomposable import decomposable
from falak_ml.forecast.demand import demand_model
from falak_ml.forecast.error_correction import vecm, vecm_quantiles
from falak_ml.forecast.error_correction import vecm_samples
from falak_ml.forecast.fitted_classification import FittedClassification
from falak_ml.forecast.fitted_classification import fit_classification
from falak_ml.forecast.fitted_classification import load_classification
from falak_ml.forecast.fitted_classification import backtest_class_paths
from falak_ml.forecast.four_theta import four_theta
from falak_ml.forecast.grouped_regression import FittedGroupedRegression
from falak_ml.forecast.grouped_regression import LagGroup
from falak_ml.forecast.grouped_regression import fit_grouped_regression
from falak_ml.forecast.grouped_regression import grouped_backtest
from falak_ml.forecast.harmonic import fit_harmonic, harmonic
from falak_ml.forecast.hurdle import hurdle_model, hurdle_quantiles
from falak_ml.forecast.hurdle import hurdle_samples
from falak_ml.forecast.intermittent import intermittent
from falak_ml.forecast.joint import joint_scores, mix_samples
from falak_ml.forecast.joint import sample_quantiles
from falak_ml.forecast.joint_neural import joint_neural
from falak_ml.forecast.joint_neural import joint_neural_samples
from falak_ml.forecast.joint_neural import FittedJointNeural
from falak_ml.forecast.joint_neural import load_joint_neural
from falak_ml.forecast.kalman import KalmanSystem, kalman, kalman_samples
from falak_ml.forecast.kernel_npts import kernel_npts, kernel_npts_samples
from falak_ml.forecast.mfles import auto_mfles, mfles
from falak_ml.forecast.mixed import MixedRun, aggregate_periods, mixed_run
from falak_ml.forecast.multivariate_classification import (
    fit_multivariate_classification,
)
from falak_ml.forecast.multivariate_classification import (
    FittedMultivariateClassification,
)
from falak_ml.forecast.multivariate_classification import (
    backtest_multivariate_classification,
)
from falak_ml.forecast.n4sid import fit_n4sid, N4SIDFit, n4sid
from falak_ml.forecast.n4sid import n4sid_samples
from falak_ml.forecast.negative_binomial import negative_binomial_model
from falak_ml.forecast.negative_binomial import (
    negative_binomial_quantiles,
)
from falak_ml.forecast.negative_binomial import negative_binomial_samples
from falak_ml.forecast.neural import neural, load_neural, FittedNeural
from falak_ml.forecast.neural import neural_samples
from falak_ml.forecast.neural_training import StopAtMAE, TrainingOptions
from falak_ml.forecast.npts import npts, npts_samples
from falak_ml.forecast.panel import prepare
from falak_ml.forecast.patchtstfm import patchtstfm_model
from falak_ml.forecast.patchtstfm import patchtstfm_quantiles
from falak_ml.forecast.pooled import distributed_model
from falak_ml.forecast.pretrained import pretrained
from falak_ml.forecast.regression import regression
from falak_ml.forecast.regression_cv import regression_backtest
from falak_ml.forecast.regression_cv import RegressionBacktest
from falak_ml.forecast.smoothing import auto_ces, auto_ets, ets
from falak_ml.forecast.state_space import sarimax, varmax
from falak_ml.forecast.state_space import state_space_quantiles
from falak_ml.forecast.state_space import state_space_samples
from falak_ml.forecast.state_space import state_space_arima
from falak_ml.forecast.state_space import state_space_varima
from falak_ml.forecast.statistical import statistical_model
from falak_ml.forecast.statsforecast_fit import FittedStatsForecast
from falak_ml.forecast.statsforecast_fit import fit_statsforecast
from falak_ml.forecast.neuralforecast_models import neuralforecast_model
from falak_ml.forecast.neuralforecast_models import (
    neuralforecast_quantiles,
)
from falak_ml.forecast.statsforecast_models import statsforecast_model
from falak_ml.forecast.statsforecast_models import statsforecast_quantiles
from falak_ml.forecast.t0 import t0_model, t0_quantiles
from falak_ml.forecast.tabular import tabular_models, auto_tabular
from falak_ml.forecast.theta import ThetaFit, auto_theta, fit_theta
from falak_ml.forecast.theta_selection import select_four_theta
from falak_ml.forecast.timesfm import timesfm_model, timesfm_quantiles
from falak_ml.forecast.timesfm3 import timesfm3_model, timesfm3_quantiles
from falak_ml.forecast.tirex import tirex_model, tirex_quantiles
from falak_ml.forecast.tirex import tirex2_model, tirex2_quantiles
from falak_ml.forecast.toto import toto_model, toto_quantiles
from falak_ml.forecast.toto1 import toto1_model, toto1_quantiles
from falak_ml.forecast.vector import varima, varima_samples
from falak_ml.forecast.winter import holt_winters, holt_winters_samples

__all__ = [
    "BoostedRegression",
    "BoostingCV",
    "FittedClassification",
    "FittedGroupedRegression",
    "FittedJointNeural",
    "FittedMultivariateClassification",
    "FittedNeural",
    "FittedStatsForecast",
    "KalmanSystem",
    "LagGroup",
    "MixedRun",
    "N4SIDFit",
    "RegressionBacktest",
    "StopAtMAE",
    "ThetaFit",
    "TrainingOptions",
    "aggregate_baseline",
    "aggregate_periods",
    "allocate",
    "allocate_samples",
    "arima",
    "auto_arima",
    "auto_ces",
    "auto_ets",
    "auto_mfles",
    "auto_tabular",
    "auto_theta",
    "backtest_class_paths",
    "backtest_classification",
    "backtest_multivariate_classification",
    "bats",
    "chronos_model",
    "chronos_quantiles",
    "classification_scores",
    "decomposable",
    "defaults",
    "demand_model",
    "distributed_model",
    "ets",
    "fit_boosted_cv",
    "fit_boosted_regression",
    "fit_classification",
    "fit_grouped_regression",
    "fit_harmonic",
    "fit_multivariate_classification",
    "fit_n4sid",
    "fit_statsforecast",
    "fit_theta",
    "four_theta",
    "grouped_backtest",
    "harmonic",
    "holt_winters",
    "holt_winters_samples",
    "hurdle_model",
    "hurdle_quantiles",
    "hurdle_samples",
    "intermittent",
    "joint_neural",
    "joint_neural_samples",
    "joint_scores",
    "kalman",
    "kalman_samples",
    "kernel_npts",
    "kernel_npts_samples",
    "load_classification",
    "load_joint_neural",
    "load_neural",
    "mfles",
    "mix_samples",
    "mixed_run",
    "n4sid",
    "n4sid_samples",
    "negative_binomial_model",
    "negative_binomial_quantiles",
    "negative_binomial_samples",
    "neural",
    "neural_samples",
    "npts",
    "npts_samples",
    "patchtstfm_model",
    "patchtstfm_quantiles",
    "poisson_model",
    "poisson_quantiles",
    "poisson_samples",
    "predict_proba",
    "prepare",
    "pretrained",
    "prophet",
    "prophet_samples",
    "regression",
    "regression_backtest",
    "run_classification",
    "sample_quantiles",
    "sarimax",
    "seasonal",
    "select_four_theta",
    "state_space_arima",
    "state_space_quantiles",
    "state_space_samples",
    "state_space_varima",
    "statistical_model",
    "neuralforecast_model",
    "neuralforecast_quantiles",
    "statsforecast_model",
    "statsforecast_quantiles",
    "t0_model",
    "t0_quantiles",
    "tabular_models",
    "tbats",
    "timesfm3_model",
    "timesfm3_quantiles",
    "timesfm_model",
    "timesfm_quantiles",
    "tirex2_model",
    "tirex2_quantiles",
    "tirex_model",
    "tirex_quantiles",
    "toto1_model",
    "toto1_quantiles",
    "toto_model",
    "toto_quantiles",
    "varima",
    "varima_samples",
    "varmax",
    "vecm",
    "vecm_quantiles",
    "vecm_samples",
]
