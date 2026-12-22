# From observations to a forecast

Start with Python 3.11 or later and `python -m pip install '.[forecast]'`
from a checkout. This entire example runs with pandas, NumPy, SciPy and
scikit-learn. Replace [daily.csv](../examples/daily.csv) with your
[own data](forecast-panel.md#replace-the-sample). Use one row per
`unique_id` and time `ds`, a numeric target `y`, and optionally the date
the value became available, `available_at`.

## Pick a model on earlier dates

The two stores in the example have 91 days of sales each. Choose a
model on 28 historical decisions. Reserve the following 14 for an
independent check of how often the chosen model gets the direction wrong.

```python
from falak_ml import forecast

sales = "examples/daily.csv"
models = {
    "last week": forecast.seasonal(7),
    "ridge": forecast.model("ridge", strategy="direct", lags=[1, 7, 14]),
    "trees": forecast.model("forest"),
    "moves": forecast.direction_model(),
    "balanced": forecast.model("pretrained"),
}
choice = forecast.tune(
    sales, models, horizon=1, windows=28, holdout=14, direction=True
)
print(choice.validation[["model", "n", "n_misses", "miss_rate", "mae"]])
print(choice.best_model)
print(choice.holdout)
print(forecast.predict(sales, choice.best, horizon=1))
```

Each origin sees only values released strictly before it. A miss means
the forecast and actual value moved in different directions from the
last released training value. A flat outcome counts as its own direction.
Remove `direction=True` to select by mean absolute error.
Keep the reserved dates out of subsequent model design decisions.
For more candidates, use a [parameter grid or Optuna](tuning.md).

## Explore uncertainty and investigate surprises

[Estimate up, flat and down probabilities](probability.md) from simulated
futures, compare their historical Brier scores or train quantile regressors.

Use a fixed model to produce a new forecast and review prior decisions.
Each simulated path adds a complete past forecast error to the new point
forecast, drawing the same date for both stores to preserve shared shocks.

```python
run = forecast.run(
    sales, {"ridge": models["ridge"]}, horizon=1, windows=42,
    select=False, ensemble=False,
)
draws = forecast.paths(run, model="ridge", num_samples=1000, seed=17)
print(draws.groupby("sample")["prediction"].sum().quantile([0.05, 0.95]))
checks = forecast.anomalies(run.backtest, model="ridge")
print(checks.loc[checks["is_anomaly"], ["unique_id", "ds", "actual"]])
```

Check how often the backtest intervals contained actual values before
using a range for planning. A short history contains few distinct shocks.

## Extend the workflow

| Goal | Guide |
| --- | --- |
| Check which workflows fit your data | [Coverage and remaining work](gaps.md) |
| Train on different history lengths | [Global regression](global.md), [M4 comparison](compare-global.md), [ensemble results](m4-ensemble.md) |
| Try another estimator | [Model catalog](forecast-catalog.md), [custom regression](regression.md), [statistical methods](statistical.md) |
| Build features or use future inputs | [Lag features](lags.md), [matching conditions](partitioned.md), [matching events](lookup.md), [publication dates](forecast-panel.md) |
| Train and save a network | [Neural forecasts](neural.md), [temporal fusion settings](tft.md), [offline pretrained models](pretrained.md) |
| Inspect misses | [Direction models](direction-model.md), [paired comparisons](forecast-comparison.md), [historical benchmark](forecast-misses.md) |
| Quantify uncertainty | [Paths and quantiles](paths.md), [whole-path bands](trajectory.md), [quantile regression](tabular-quantiles.md), [group totals](hierarchy.md), [reconciliation](reconciliation.md) |
| Process new observations | [Incremental fitting](online.md), [anomaly detection](anomalies.md) |
| Scale across workers | [Independent calendars](independent.md), [pooled training](forecast-pooled.md) |

### Data and features

| Goal | Guide |
| --- | --- |
| Work without dates | [Integer steps](step-index.md) |
| Build training windows | [Changing groups](grouped-regression.md), [target transformations](target-steps.md), [row budgets](training-budget.md) |
| Prepare a Polars panel | [Business calendars](polars-calendar.md), [categorical inputs](polars-categories.md), [automatic comparison](polars-auto.md) |
| Forecast related series | [Multiple keys](grouped-panel.md), [component arithmetic](component-math.md), [per-series encoders](series-encoders.md) |
| Build Polars features | [External measurements](polars-exogenous.md), [custom windows](polars-windows.md), [performance comparison](polars-benchmark.md) |
| Fit and deploy in Polars | [Model selection](polars-tuning.md), [boosting rounds](polars-boosting.md), [prediction intervals](polars-calibration.md), [changing the horizon](polars-horizon.md) |
| Try a real dataset | [Example datasets](datasets.md), [energy and air quality](series.md) |
| Generate controlled histories | [Simulated panels](simulation.md), [holidays and scheduled events](events.md) |
| Check patterns and gaps | [Resampling](resampling.md), [diagnostics](diagnostics.md), [dynamic time warping](dtw.md), [signal filters](filtering.md), [split at gaps](segments.md) |
| Prepare data inside each fold | [Reversible transforms](pipeline.md), [calendar encoders](encoders.md) |
| Derive features | [Window calculations](window.md), [local times](time-features.md), [static categories](static.md), [lags by feature](covariate-lags.md) |
| Control which observations count | [Training weights](regression-weights.md), [inputs by lead](forecast-inputs.md) |

### Models and evaluation

| Goal | Guide |
| --- | --- |
| Choose a model per series | [FourTheta search](four-theta-selection.md), [conditional seasonality](prophet-terms.md), [local fallbacks](local-fallback.md) |
| Customize neural training | [PyTorch components](neural-training-options.md), [static embeddings](neural-panel.md), [training windows](neural-dataset.md) |
| Work with a new population | [Measure changes in the mix of series](density-ratio.md), [transfer intervals](transfer-intervals.md) |
| Analyze joint scenarios | [Transform observations](component-map.md), [trailing summaries](component-rolling.md), [aggregate demand](component-reductions.md) |
| Inspect a prediction | [Forecast distributions](distribution-plots.md), [attention and feature contributions](explanation-plots.md) |
| Learn shared dynamics | [State-space identification](n4sid.md), [error correction](error-correction.md) |
| Estimate totals from forecast paths | [Exponential smoothing](smoothing-paths.md), [Theta](theta-distribution.md) |
| Check forecasts on new observations | [Independent panels](predictor-panel.md), [rolling recalibration](recalibration.md), [whole forecast windows](joint-intervals.md) |
| Plan a comparison | [Check model capabilities](capabilities.md), [compare local and trained models](predictor-local.md), [compare boosting rounds](boosting-cv.md) |
| Estimate a distribution | [Count regression](count-regression.md), [forest paths](forest-distribution.md), [automatic quantile selection](auto-quantiles.md) |
| Forecast sequences of events | [Simulate and score class paths](class-paths.md) |
| Train and inspect a neural model | [Choose the batch size](batch-size.md), [explain predictions](neural-shap.md) |
| Explain forecast errors | [Residuals](residuals.md), [error thresholds](tolerance.md) |
| Plan for sparse demand | [Intermittent sample paths](intermittent-paths.md), [promotions and stock levels](hurdle.md) |
| Model demand and trends | [Aggregate across time](aggregate-baseline.md), [Holt-Winters](holt-winters.md), [kernel-weighted sampling](kernel-npts.md), [rolling drift](rolling-drift.md) |
| Generate forecast paths | [Boosted distributions](boosted-distribution.md), [Prophet samples](prophet-samples.md) |
| Fit statistical forecasts | [State space](state-space.md), [StatsForecast](statsforecast-models.md), [mixed frequencies](midas.md), [adjust for covariates](covariate-adjustment.md) |
| Compare pooled models | [Automatic tabular training](tabular.md), [stop boosting early](boosting.md) |
| Predict related series together | [Multivariate networks and sample paths](joint-neural.md) |
| Predict a class | [Multiclass forecasts](classification.md), [probability calibration](classification-calibration.md) |
| Compare neural architectures | [Reuse training windows](neural-dataset.md), [choose a learning rate](learning-rate.md) |
| Adapt a network | [Transfer to new series](neural-transfer.md), [fine-tune a checkpoint](refine.md) |
| Measure business impact | [Weight errors and evaluate threshold probabilities](weighted-scores.md) |
| Evaluate forecasts | [Plot forecasts](plot-forecast.md), [choose metrics](metrics.md), [compare losses by lead](loss_tests.md), [errors by date](date_scores.md) |
| Check uncertainty and constraints | [Select models by quantile loss](quantile-selection.md), [calibrate quantiles](cqr.md), [fix totals](allocate.md) |
| Investigate a forecast | [Explain a fitted regression](shap_values.md), [combine anomaly scores](detection.md), [detect incidents](incidents.md) |

### Testing and deployment

| Goal | Guide |
| --- | --- |
| Operate an ensemble | [Tune and blend](predictor-portfolio.md), [refit selected models](predictor-refit.md), [update online](live-predictor.md) |
| Train XGBoost on a cluster | [Use Ray](ray-xgboost.md), [use Spark](spark-xgboost.md) |
| Evaluate alerts | [Trace windows back to dates](window-scores.md), [measure detection delays](alert-evaluation.md) |
| Train with Polars | [Weight observations](polars-weights.md), [keep training scales fixed](polars-frozen.md), [check future inputs](polars-known.md), [inspect fitted values](polars-fitted-values.md) |
| Transform targets in Polars | [Box-Cox](polars-boxcox.md), [automatic differences](polars-differences.md), [panel-wide transforms](polars-global.md) |
| Maintain a Polars forecast | [Calendar features](polars-dates.md), [update selected series](polars-partial.md) |
| Validate Polars models | [Fit options](polars-fit-options.md), [prepare features](polars-preprocess.md), [retrieve fitted values by fold](polars-cv-fitted.md) |
| Replay earlier forecasts | [Frozen predictors](predictor-replay.md), [Polars](polars-cv.md), [Dask](distributed-cv.md), [walk-forward timing](performance.md) |
| Train on a cluster | [Dask DataFrames](distributed-frame.md), [sample weights](distributed-weights.md), [reuse training data](distributed-preprocessing.md) |
| Maintain a predictor | [Tune candidates](predictor-tuning.md), [schedule refits](predictor-refits.md), [load selected models](predictor-store.md) |
| Fit Ridge across workers | [Inspect and reuse the training data](distributed-ridge-preprocessing.md), [update as data arrive](ridge-stream.md) |
| Check predictions in use | [Anomaly monitoring](monitor.md), [identify affected sensors](component-detector.md), [appliance energy comparison](forecast-energy.md) |
| Deploy a fitted model | [MLflow](mlflow.md), [ONNX](onnx.md), [release checks](operations.md) |
| Reduce serving costs | [Keep selected models](predictor-compact.md), [replace histories](replace-history.md) |

## Migrate existing pipelines

| Goal | Guide |
| --- | --- |
| Migrate training inputs | [Lag designs](portable-lags.md), [known inputs after a gap](covariate-blocks.md), [neural lead times](neural-shift.md) |
| Compare multistage forecasts | [Layered ensembles](layered-points.md), [restore joint forecast samples](component-transform.md) |
| Estimate forecast ranges | [ARIMA and AutoARIMA](arima-distributions.md), [NPTS quantiles](npts-quantiles.md), [count regression](negative-binomial.md) |
| Deploy a forecast | [Local model checkpoints](checkpoints.md), [bounded reconciliation](bounded.md), [detect a shift in errors](cusum.md) |
| Compare lag calculations | [Reproduce the MLForecast comparison](lag-reference.md) |
| Compare decisions | [Custom losses](custom-scores.md), [inventory costs](inventory.md), [signal limits](signal-limits.md), [layered quantile forecasts](layered.md) |

The `platform` extra includes the tools for distributed training and
automated tuning. Install PyTorch separately for neural models.
Use the [migration guide](migration.md) to compare your existing model
and its Falak replacement on identical cutoffs. External comparisons
run from the repository's `benchmarks` directory.
