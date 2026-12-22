# SPDX-License-Identifier: SUL-1.0
"""Tells type checkers which names the forecasting package exports."""

from collections import abc
from typing import overload

from falak_ml.forecast import _horizon_features
from falak_ml.forecast._inputs import *
from falak_ml.forecast._learners import *

# Listed one by one because a starred name would hide the overloads below.
from falak_ml.forecast._managed import (
    AutoForecast as AutoForecast,
    AutoResult as AutoResult,
    BatchSizeTest as BatchSizeTest,
    Blend as Blend,
    Choice as Choice,
    FittedRegression as FittedRegression,
    GroupedPanel as GroupedPanel,
    IncrementalRegression as IncrementalRegression,
    LayeredEnsemble as LayeredEnsemble,
    LayeredQuantiles as LayeredQuantiles,
    LeakageWarning as LeakageWarning,
    LearningRateTest as LearningRateTest,
    LivePredictor as LivePredictor,
    ModelCapabilities as ModelCapabilities,
    NewItemForecast as NewItemForecast,
    ONNXForecaster as ONNXForecaster,
    OnlineForecaster as OnlineForecaster,
    OrderPlan as OrderPlan,
    PortfolioResult as PortfolioResult,
    Predictor as Predictor,
    PredictorStore as PredictorStore,
    PredictorTuningResult as PredictorTuningResult,
    PreparedRegression as PreparedRegression,
    Ranking as Ranking,
    Run as Run,
    Settings as Settings,
    SignalLimits as SignalLimits,
    StaggeredPredictor as StaggeredPredictor,
    StaggeredQuantiles as StaggeredQuantiles,
    TrainingBudget as TrainingBudget,
    TuningResult as TuningResult,
    adapt_predictor as adapt_predictor,
    advanced as advanced,
    auto as auto,
    auto_forecast as auto_forecast,
    auto_search as auto_search,
    backtest as backtest,
    backtest_staggered as backtest_staggered,
    batch_size_test as batch_size_test,
    blend as blend,
    checkpoint_model as checkpoint_model,
    compact_predictor as compact_predictor,
    compare as compare,
    export_onnx as export_onnx,
    file_sha256 as file_sha256,
    finetune_chronos as finetune_chronos,
    finetune_patchtstfm as finetune_patchtstfm,
    finetune_t0 as finetune_t0,
    finetune_timesfm as finetune_timesfm,
    finetune_timesfm3 as finetune_timesfm3,
    finetune_tirex as finetune_tirex,
    finetune_tirex2 as finetune_tirex2,
    finetune_toto as finetune_toto,
    finetune_toto1 as finetune_toto1,
    finetuned_chronos_model as finetuned_chronos_model,
    finetuned_model as finetuned_model,
    finetuned_quantiles as finetuned_quantiles,
    fit_online as fit_online,
    fit_signal_limits as fit_signal_limits,
    forecast_new_items as forecast_new_items,
    forecast_with_short_items as forecast_with_short_items,
    grid as grid,
    hub_model as hub_model,
    incremental_regression as incremental_regression,
    layered_ensemble as layered_ensemble,
    layered_quantiles as layered_quantiles,
    learning_rate_test as learning_rate_test,
    load_mlflow as load_mlflow,
    load_object as load_object,
    load_onnx as load_onnx,
    load_regression as load_regression,
    local_fallback as local_fallback,
    log_mlflow as log_mlflow,
    model as model,
    model_capabilities as model_capabilities,
    model_names as model_names,
    new_item_models as new_item_models,
    order_plan as order_plan,
    predict as predict,
    predict_staggered as predict_staggered,
    predictor_leaderboard as predictor_leaderboard,
    preprocess_regression as preprocess_regression,
    rank as rank,
    read_grouped as read_grouped,
    refit_predictor as refit_predictor,
    refresh_predictor as refresh_predictor,
    replay_predictor as replay_predictor,
    run as run,
    run_independent as run_independent,
    save_object as save_object,
    save_regression as save_regression,
    search_preset as search_preset,
    search_preset_names as search_preset_names,
    tune as tune,
    tune_portfolio as tune_portfolio,
    tune_predictor as tune_predictor,
)
from falak_ml.forecast._measures import *
from falak_ml.forecast._parallel import *
from falak_ml.forecast._probability import *
from falak_ml.forecast._seasonal_search import (
    seasonal_search as seasonal_search,
)
from falak_ml.forecast._transformed_regression import TransformedRegression
from falak_ml.forecast.alignment_plots import plot_alignment as plot_alignment
from falak_ml.forecast.anomaly_suite import AnomalyReplay as AnomalyReplay
from falak_ml.forecast.anomaly_suite import AnomalyScorer as AnomalyScorer
from falak_ml.forecast.anomaly_suite import AnomalySuite as AnomalySuite
from falak_ml.forecast.anomaly_suite import (
    fit_anomaly_suite as fit_anomaly_suite,
)
from falak_ml.forecast.baseline_quantiles import (
    baseline_quantiles as baseline_quantiles,
)
from falak_ml.forecast.component_hierarchy import (
    ComponentHierarchy as ComponentHierarchy,
)
from falak_ml.forecast.component_pipeline import (
    ComponentPipeline as ComponentPipeline,
)
from falak_ml.forecast.component_pipeline import (
    fit_component_pipeline as fit_component_pipeline,
)
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.delayed import DelayedPredictor as DelayedPredictor
from falak_ml.forecast.delayed import fit_delayed as fit_delayed
from falak_ml.forecast.distributed_lags import (
    distributed_lag_model as distributed_lag_model,
)
from falak_ml.forecast.distributed_prediction import (
    predict_distributed_frame as predict_distributed_frame,
)
from falak_ml.forecast.ett import ett_benchmark as ett_benchmark
from falak_ml.forecast.ett import ETTBenchmark as ETTBenchmark
from falak_ml.forecast.explorer import explore_forecast as explore_forecast
from falak_ml.forecast.explorer import ForecastExplorer as ForecastExplorer
from falak_ml.forecast.fast_dtw import fast_dtw as fast_dtw
from falak_ml.forecast.gaussian_quantiles import (
    gaussian_quantiles as gaussian_quantiles,
)
from falak_ml.forecast.historical_shap import (
    historical_shap_values as historical_shap_values,
)
from falak_ml.forecast.historical_shap import (
    plot_shap_summary as plot_shap_summary,
)
from falak_ml.forecast.joint_classification import (
    backtest_joint_classification as backtest_joint_classification,
)
from falak_ml.forecast.joint_classification import (
    fit_joint_classification as fit_joint_classification,
)
from falak_ml.forecast.joint_classification import (
    FittedJointClassification as FittedJointClassification,
)
from falak_ml.forecast.masked_tabular import masked_tabular as masked_tabular
from falak_ml.forecast.neural_store import fit_from_store as fit_from_store
from falak_ml.forecast.neural_store import (
    predict_from_store as predict_from_store,
)
from falak_ml.forecast.neural_store import series_windows as series_windows
from falak_ml.forecast.neural_store import WindowStore as WindowStore
from falak_ml.forecast.ray_lightgbm import fit_ray_lightgbm as fit_ray_lightgbm
from falak_ml.forecast.regression import _Regression
from falak_ml.forecast.spark_lightgbm import (
    fit_spark_lightgbm as fit_spark_lightgbm,
)
from falak_ml.forecast.transforms import _Transform

# The recipe decides the class of the fitted model. The function in fitted.py
# has the same parameters and documents them.
@overload
def fit_regression(
    data: DataSource,
    model: _Regression | None = None,
    *,
    horizon: int | abc.Sequence[int] = 1,
    output_chunk_shift: int = 0,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    known_by_horizon: _horizon_features.Selection | None = None,
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    training_budget: TrainingBudget | None = None,
    fitted: bool | int = False,
    keep_last_n: int | None = None,
) -> FittedRegression: ...
@overload
def fit_regression(
    data: DataSource,
    model: _Transform,
    *,
    horizon: int | abc.Sequence[int] = 1,
    output_chunk_shift: int = 0,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    known_by_horizon: _horizon_features.Selection | None = None,
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    training_budget: TrainingBudget | None = None,
    fitted: bool | int = False,
    keep_last_n: int | None = None,
) -> TransformedRegression: ...
