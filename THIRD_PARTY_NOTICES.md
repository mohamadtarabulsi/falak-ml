# Third-party code

Falak ML as a whole uses the [Sustainable Use License](LICENSE). Code
that Falak adapted from other projects keeps its original terms, the
[Apache License, Version 2.0](LICENSES/Apache-2.0.txt) unless a section below
says otherwise. Each modified file identifies its source and changes.

## MLForecast 1.1.0

Copyright 2021 Nixtla

`src/falak_ml/forecast/_seasonal_search.py` adapts
[`AutoMLForecast._seasonality_based_config`](https://github.com/Nixtla/mlforecast/blob/a1609efddf8cf1a83510a50cd5487b66f32271c6/mlforecast/auto.py#L308-L445).
Falak bounds seasonal and horizon lags, rolling windows and target
transformations by the history available in each training fold. It uses
Falak estimators and can replay settings outside the tuning study.

`src/falak_ml/forecast/polars_replay.py` adapts the recursive replay in
[MLForecast._compute_recursive_fitted_values_on_demand](https://github.com/Nixtla/mlforecast/blob/a1609efddf8cf1a83510a50cd5487b66f32271c6/mlforecast/forecast.py).
Falak batches independent recursive paths in Polars and checks feature
availability at each original forecast date.

`src/falak_ml/forecast/_distributed_static.py` adapts the static feature
checks in [TimeSeries._fit](https://github.com/Nixtla/mlforecast/blob/a1609efddf8cf1a83510a50cd5487b66f32271c6/mlforecast/core.py).
Falak checks numeric features on each worker and compares incoming values to
the saved feature values when restoring or updating a model.

`src/falak_ml/forecast/_boosting_series.py` adapts the per-series MAPE
and RMSE reductions from [mlforecast/lgb_cv.py](https://github.com/Nixtla/mlforecast/blob/a1609efddf8cf1a83510a50cd5487b66f32271c6/mlforecast/lgb_cv.py#L27-L66).
Falak scales errors and weights for numerical stability, rejects zero targets
for MAPE and supports lead weights within each series.

`src/falak_ml/forecast/_boosting_stages.py` adapts the fold weights,
synchronized training and evaluation schedule from
[`LightGBMCV`](https://github.com/Nixtla/mlforecast/blob/a1609efddf8cf1a83510a50cd5487b66f32271c6/mlforecast/lgb_cv.py#L205-L502).
Falak normalizes weights, limits the final batch to the remaining rounds
and scores release-aware pandas and Polars forecasts across engines.

The exponentially weighted mean in `src/falak_ml/forecasting.py`
adapts [`_ewm_from_agg` in lag_transforms.py](https://github.com/Nixtla/mlforecast/blob/a1609efddf8cf1a83510a50cd5487b66f32271c6/mlforecast/lag_transforms.py#L1502-L1527).
Falak updates each series separately and checks the publication times of
the inputs before using the result.

`src/falak_ml/forecast/exogenous.py` adapts the feature names and
assembly loop of [`transform_exog`](https://github.com/Nixtla/mlforecast/blob/a1609efddf8cf1a83510a50cd5487b66f32271c6/mlforecast/feature_engineering.py#L15-L69).
Falak uses its own lag calculations, accepts Series and per-column
release times and returns publication times for each derived feature.

`src/falak_ml/forecast/_polars_transfer.py` adapts
[`_add_signed_transfer_intervals`](https://github.com/Nixtla/mlforecast/blob/a1609efddf8cf1a83510a50cd5487b66f32271c6/mlforecast/conformal_prediction.py#L342).
Falak uses Polars expressions, separate released scores for each series
and exact finite-sample ranks for the two tails.

`src/falak_ml/forecast/_transfer_intervals.py` adapts
[`_robust_scale_ratio` in conformal_prediction.py](https://github.com/Nixtla/mlforecast/blob/a1609efddf8cf1a83510a50cd5487b66f32271c6/mlforecast/conformal_prediction.py#L815-L839).
Falak uses a relative numerical tolerance, compares average errors when
both spreads cannot be estimated and rejects a one-sided zero sample.

`src/falak_ml/forecast/_tuning_loss.py` adapts `mlforecast_objective` in
[mlforecast/optimization.py](https://github.com/Nixtla/mlforecast/blob/a1609efddf8cf1a83510a50cd5487b66f32271c6/mlforecast/optimization.py).
Falak filters released labels at each origin, isolates callback inputs,
checks for finite scalar results and reports loss with forecast diagnostics.

`src/falak_ml/forecast/partial_updates.py` adapts `TimeSeries.update` in
[mlforecast/core.py](https://github.com/Nixtla/mlforecast/blob/a1609efddf8cf1a83510a50cd5487b66f32271c6/mlforecast/core.py).
Falak partitions mixed arrivals in pandas, requires explicit opt-in,
supports transformed targets and stages every change until all items pass
their publication and continuity checks.

## utilsforecast 0.2.17

Copyright 2022, fastai

`src/falak_ml/forecast/_polars_bands.py` adapts
[`add_insample_levels`](https://github.com/Nixtla/utilsforecast/blob/v0.2.17/utilsforecast/processing.py#L1043-L1074)
under the [Apache License, Version 2.0](LICENSES/Apache-2.0.txt). Falak estimates residual
scales separately by series and lead, normalizes large values and returns
a long Polars table.

## Darts 0.48.1

Copyright 2019 Unit8 SA

`src/falak_ml/forecast/datasets.py` adapts
[`ElectricityDataset._to_multi_series`](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/datasets/datasets.py).
Falak optionally selects the first through last nonzero reading by position,
retains internal zeros and client IDs and raises on a wholly inactive meter.
The loaders fetch data separately. See [dataset credits](docs/datasets.md).

The scaled errors in `src/falak_ml/scaled_errors.py` adapt
[`ase`, `mase` and `rmsse`](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/metrics/metrics.py)
and [`_get_error_scale`](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/metrics/utils.py).
Falak takes one-dimensional numeric arrays and a separate training history,
normalizes values before squaring and raises an error for a zero scale.

`src/falak_ml/forecast/four_theta.py` and
`src/falak_ml/forecast/theta_selection.py` adapt the Darts 0.48.1
[FourTheta fit](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/theta.py#L302-L410)
and [model selection](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/theta.py#L456-L525).
Falak blends positive components in log space, checks the release calendar
and offers RMSE alongside rolling validation.

`src/falak_ml/forecast/classical.py` adapts
[Prophet.predict_raw](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/prophet_model.py)
to report forecast components for each series. Falak checks dates and
finite component values and restores the supplied row order.

`src/falak_ml/forecast/_pickup_datasets.py` adapts the
[UberTLCDataset aggregation](https://github.com/unit8co/darts/blob/0.48.1/darts/datasets/datasets.py#L588-L682).
Falak verifies the original archive, counts selected locations in chunks
and preserves gaps outside each location's active span.

`src/falak_ml/forecast/seasonality.py` adapts
[`check_seasonality` and `_bartlett_formula`](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/utils/statistics.py#L41-L137).
Falak computes autocorrelations of finite vectors with NumPy, checks
positive peaks through the inclusive lag limit and reselects the period
at each forecast origin.

`src/falak_ml/forecast/window_scores.py` adapts
[`FittableAnomalyScorer._fun_window_agg`](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/ad/scorers/scorers.py#L695-L730).
Falak groups dated windows by stream, preserves gaps, filters scores by
publication time and reports each date's contributing count and latest release.

`src/falak_ml/forecast/attention_plots.py` adapts
[`TFTExplainer.plot_attention`](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/explainability/tft_explainer.py#L426-L459)
and [`TFTExplainer._plot_cov_selection`](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/explainability/tft_explainer.py#L667-L691).
Falak validates recorded weights, selects forecast blocks, channels and
quantile conditions, labels patch ranges and retains the combined weight
of remaining variables.

`src/falak_ml/forecast/distribution_plots.py` adapts
[`plot_hist`](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/utils/statistics.py#L945-L1027).
Falak slices named axes before flattening, checks publication times and
reports empirical exceedance rates.

`src/falak_ml/forecast/_fft.py` adapts
[the seasonal lag tests and calendar matching](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/models/forecasting/fft.py#L20-L211).
Falak uses zero-padded FFT autocorrelations, requires positive peaks,
retains the first matching timestamp and groups series by selected phase.

`src/falak_ml/forecast/alert_evaluation.py` adapts
[`_max_pooling`](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/ad/utils.py#L556-L601).
Falak pools nullable reviews per calendar, preserves incomplete windows,
applies publication cutoffs and reports incident coverage and alert delays.

`src/falak_ml/forecast/_neural_categories.py` adapts
[`get_embedding_size`](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/models/components/tft_submodels.py#L35-L47).
Falak computes a width for each fitted vocabulary and caps it at 100.

- `src/falak_ml/forecast/error_diagnostics.py` adapts the fitted-normal
  histogram overlay in [`plot_residuals_analysis`](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/utils/statistics.py#L1070-L1099).
  Falak selects one released forecast stream, checks calendar coverage and
  quantifies serial dependence and normality by lead.

- `src/falak_ml/forecast/marginal_sampling.py` adapts
  [`sample_from_quantiles`](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/utils/utils.py#L626-L697).
  Falak validates forecast keys, samples in bounded batches with a local
  generator and handles opposite-signed endpoints near floating-point limits.

- `src/falak_ml/forecast/_neural_revin.py` adapts
  [`RINorm`](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/models/components/layer_norm_variants.py#L62-L136).
  Falak keeps normalization statistics local to each call, uses a positive
  scale and reverses normalization directly across the forecast horizon.
  The source includes the MIT license reproduced below with the following
  copyright notice.

```
Copyright (c) 2020 Phil Wang
```

`src/falak_ml/forecast/_neural_freeze.py` adapts
[`_setup_finetuning`](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/models/forecasting/torch_forecasting_model.py#L503)
and [`_verify_enable_finetuning`](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/models/forecasting/torch_forecasting_model.py#L808).
Falak matches case-sensitive parameter patterns, rejects unmatched names
and checks that the selected layers agree when training resumes.

`src/falak_ml/forecast/statsforecast_fit.py` adapts the
[predict and forward dispatch](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/models/forecasting/sf_model.py#L338-L373)
for fitted statistical models. Falak keeps a separate fit per series, checks
for revisions and late releases, and restores training covariate order.

`src/falak_ml/forecast/fast_dtw.py` adapts the recursive search and
window expansion from [Darts DTW](https://github.com/unit8co/darts/blob/0.48.1/darts/dataprocessing/dtw/dtw.py)
to pool vectors over time and store compact traces within clipped bands.
`src/falak_ml/forecast/alignment_plots.py` adapts
[plot_alignment](https://github.com/unit8co/darts/blob/0.48.1/darts/dataprocessing/dtw/_plot.py)
with positional axes, a connector limit and a full path view.

`src/falak_ml/forecast/_neural_tide.py` adapts `_ResidualBlock` and
`_TideModule` from [Darts TiDE](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/tide_model.py).
Falak changes the feature layout and quantile channels, skips normalization
on scalar widths and supports partial output blocks and local dropout.

`src/falak_ml/forecast/anomaly_suite.py` adapts the scoring and
fitting loops in [AnomalyModel](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/ad/anomaly_model/anomaly_model.py).
Falak shares forecasts without labels and calibrates each scorer using
release cutoffs.

`src/falak_ml/forecast/_joint_neural_linear.py` adapts the moving
average, decomposition, joint linear projections and parameter initialization
from Darts 0.48.1's [DLinear](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/dlinear.py)
and [NLinear](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/nlinear.py).
Falak uses context normalization, release masks, joint uncertainty heads
and partial forecast blocks.

`src/falak_ml/forecast/component_pipeline.py` adapts the
inverse-differencing loop in `Diff.ts_inverse_transform` (lines 242–249 of
[Darts 0.48.1](https://github.com/unit8co/darts/blob/0.48.1/darts/dataprocessing/transformers/diff.py#L242-L249),
Copyright 2019 Unit8 SA). Falak restores held-out paths from the final
training anchors, aligns component labels, broadcasts deterministic
histories and propagates release times separately for each path.

`src/falak_ml/forecast/_neural_tsmixer.py` adapts `_FeatureMixing`,
`_TimeMixing`, `_ConditionalMixerLayer` and `_TSMixerModule` from
[Darts TSMixer](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/tsmixer_model.py).
Falak uses seeded dropout, extracts features in groups and handles short
blocks with separate output heads.

`src/falak_ml/forecast/cqr.py` adapts the signed scores in
[`incs_qr`](https://github.com/unit8co/darts/blob/0.48.1/darts/metrics/metrics.py#L4194-L4197)
and the [one- or two-tail corrections](https://github.com/unit8co/darts/blob/0.48.1/darts/models/forecasting/conformal_models.py#L1866-L1879).
Falak uses exact finite-sample ranks, publication cutoffs, optional width
normalization and independently configurable tail probabilities.

`src/falak_ml/forecast/_component_index.py` adapts point lookup,
split and drop boundaries, window slicing and axis selection from Darts 0.48.1
[TimeSeries](https://github.com/unit8co/darts/blob/0.48.1/darts/timeseries.py).
Falak resolves irregular UTC observations by position, rejects empty
splits and slices release dates and fixed attributes with the observations.

`src/falak_ml/forecast/neural_store.py` adapts
`ShiftedTorchTrainingDataset._get_end_of_output_idx` from Darts 0.48.1
[training_dataset.py](https://github.com/unit8co/darts/blob/0.48.1/darts/utils/data/torch_datasets/training_dataset.py).
Falak indexes windows newest first and uses cumulative counts across series
to avoid repeating observations from shorter histories.

`src/falak_ml/forecast/_component_resample.py` adapts
[TimeSeries.resample](https://github.com/unit8co/darts/blob/0.48.1/darts/timeseries.py)
and its [supported methods](https://github.com/unit8co/darts/blob/0.48.1/darts/utils/utils.py)
from Darts 0.48.1. Falak tracks publication dates for lookups, interpolation
and reductions, checks the output size and rejects empty bins.

### pytorch-tsmixer

Darts adapts [pytorch-tsmixer v0.2.0](https://github.com/ditschuk/pytorch-tsmixer).
The original MIT license follows.

```
THE MIT License

Copyright 2023 Konstantin Ditschuneit

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

### PyTorch Forecasting

Darts credits [PyTorch Forecasting v0.9.1](https://github.com/jdb78/pytorch-forecasting/tree/v0.9.1)
for the embedding rule. The original MIT license follows.

```
THE MIT License

Copyright 2020 Jan Beitner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

`src/falak_ml/forecast/component_hierarchy.py` adapts
[`_get_summation_matrix` in reconciliation.py](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/dataprocessing/transformers/reconciliation.py).
Falak traverses hierarchies iteratively, counts each descendant only
once in a crossed hierarchy and stores nonzero indices until a dense
matrix is requested.

## AutoGluon and GluonTS

`src/falak_ml/forecast/_predictor_features.py` adapts input discovery
and required column checks from AutoGluon 1.6.4’s
[TimeSeriesFeatureGenerator](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/utils/features.py).
Falak reserves keys, availability timestamps, static fields, weights and
exclusions. Remaining numeric observations retain their input order and
are validated without imputation.

`src/falak_ml/forecast/_quantile_candidates.py` adapts the optional
failure isolation in AutoGluon 1.6.4’s [TimeSeriesTrainer.get_model_pred_dict](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/trainer/trainer.py).
Falak records the failed stage and excludes a candidate’s entire grid from
selection if any required historical or live forecasts fail. Falak resolves
the union of requested forecasts and their blend components, runs each
recipe once and restores the requested order.

`src/falak_ml/forecast/_live_journal.py` and
`src/falak_ml/forecast/_quantile_update.py` adapt the validation window
rollover in AutoGluon 1.6.4’s [TimeSeriesTrainer.update](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/trainer/trainer.py).
Falak verifies the original forecasts and release times, then replaces old
validation windows as complete sets of actuals arrive without retraining.

`src/falak_ml/forecast/baseline_quantiles.py` adapts AutoGluon
1.6.4’s [seasonal_naive_forecast](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/local/abstract_local_model.py)
and [AverageModel and SeasonalAverageModel](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/local/naive.py).
Falak checks panel alignment and release times, handles one observation,
computes all levels together and returns long-form predictions.

`src/falak_ml/forecast/gaussian_quantiles.py` adapts
`AbstractMLForecastModel._save_residuals_std` and `_add_gaussian_quantiles`
from AutoGluon 1.6.4's [tabular forecasters](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/autogluon_tabular/mlforecast.py).
Falak calibrates from released out-of-sample errors by model and item,
accounts for skipped periods and reports the calibration source.

`src/falak_ml/forecast/masked_tabular.py` adapts AutoGluon 1.6.4's
[DirectTabularModel._mask_df](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/autogluon_tabular/mlforecast.py#L528-L538).
Falak uses a configurable seed, handles short histories, checks lead and
publication times, builds lag arrays and predicts all leads directly.

`src/falak_ml/forecast/_predictor_presets.py` and
`src/falak_ml/forecast/_predictor_validation.py` adapt AutoGluon 1.6.4's
[quality presets](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/configs/predictor_presets.py),
[model families](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/configs/hyperparameter_presets.py)
and [automatic refit schedule](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/predictor.py).
Falak uses released history, native estimators and distinct validation dates
without downloading weights or requiring neural dependencies.

`src/falak_ml/forecast/_pooled_quantiles.py` adapts the joint feature
matrix and feature names from AutoGluon 1.6.1's
[tabular.py](https://github.com/autogluon/autogluon/blob/v1.6.1/timeseries/src/autogluon/timeseries/models/ensemble/array_based/regressor/tabular.py).
Falak skips the duplicate median, scales each row by its largest absolute
forecast change and learns a separate quantile from all columns using
released targets.

`src/falak_ml/forecast/_quantile_trees.py` adapts feature extraction
and per-level model training and prediction from AutoGluon 1.6.1's
[per_quantile_tabular.py](https://github.com/autogluon/autogluon/blob/v1.6.1/timeseries/src/autogluon/timeseries/models/ensemble/array_based/regressor/per_quantile_tabular.py).
Falak fits weighted corrections to the average of the available forecasts
using only released rows, scales features relative to the last observation
and sorts the resulting quantiles.

`src/falak_ml/forecast/short_items.py` adapts AutoGluon 1.6.4's
[short-series routing](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/autogluon_tabular/mlforecast.py#L398-L432).
Falak checks the complete future grid first, uses lag width and required
leads to split the items and reports the route used for each row. A full
season is sufficient to repeat seasonal values.

`src/falak_ml/forecast/intermittent_intervals.py` adapts the
[pooled quantile ranks](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/local/statsforecast.py#L434-L505)
and [nonnegative intermittent demand bounds](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/local/statsforecast.py#L570-L583).
Falak refits native demand models on published prefixes, excludes release
delays from the scored horizon and uses shorter validation windows for
short histories.

`src/falak_ml/forecast/training_budget.py` adapts the item and row
sampling in AutoGluon's
[`_generate_train_val_dfs`](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/autogluon_tabular/mlforecast.py#L218-L258).
Falak seeds both draws, budgets each estimator before allocating the dense
training matrix and preserves positive weight for each forecast lead.

`src/falak_ml/forecast/calendar_lags.py` adapts AutoGluon's
[frequency aliases](https://github.com/autogluon/autogluon/blob/41b497e335aa86d649402a378b2777b97bac5e25/timeseries/src/autogluon/timeseries/utils/datetime/base.py),
[reference periods](https://github.com/autogluon/autogluon/blob/41b497e335aa86d649402a378b2777b97bac5e25/timeseries/src/autogluon/timeseries/utils/datetime/seasonality.py) and
[lag neighborhoods](https://github.com/autogluon/autogluon/blob/41b497e335aa86d649402a378b2777b97bac5e25/timeseries/src/autogluon/timeseries/utils/datetime/lags.py).
`src/falak_ml/forecast/time_features.py` adapts AutoGluon's
[time features](https://github.com/autogluon/autogluon/blob/41b497e335aa86d649402a378b2777b97bac5e25/timeseries/src/autogluon/timeseries/utils/datetime/time_features.py).
The calendar features, periods and lags build on GluonTS
[time features](https://github.com/awslabs/gluonts/blob/28fc169753f3f61c6a6d2e7d4cc45181362128e8/src/gluonts/time_feature/_base.py),
[seasonality](https://github.com/awslabs/gluonts/blob/28fc169753f3f61c6a6d2e7d4cc45181362128e8/src/gluonts/time_feature/seasonality.py)
and [lags](https://github.com/awslabs/gluonts/blob/28fc169753f3f61c6a6d2e7d4cc45181362128e8/src/gluonts/time_feature/lag.py).
Falak uses rational arithmetic for fractional cycles, applies the maximum lag
to every offset, checks frequency direction and returns an immutable tuple.
Calendar inputs support local time, cyclic encodings and zero-based quarters.

The original notices follow.

```
AutoML for Text, Image, and Tabular Data
Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
```

```
Gluon Time Series
Copyright 2018-2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
```
