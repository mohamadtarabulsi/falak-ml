# Migrate a forecasting workflow to Falak

Start with the series, dates and forecasts from one production run. Match
the training cutoff, forecast horizon and feature release times. Compare
new forecasts against the saved values before changing model settings.

The forecasting package runs independently of Darts, MLForecast and
AutoGluon. If you used the earlier `darts` or `mlforecast` extras,
install `.[forecast]` for the native models. The optional
[reference models](../benchmarks/reference_models.py) live in the source
checkout. Reproduce a [matched regression](compare-global.md) in a separate
environment with `uv sync --locked --group benchmarks --extra forecast`.

## Choose a starting point

| Existing workflow | First Falak step |
| --- | --- |
| Darts | Look up your model and options in [Move from Darts](from-darts.md). Use [components](components.md) for multiple targets and [sample paths](paths.md) for distributions. |
| MLForecast fit and predict | Recreate the lag matrix with [lag features](lags.md) and compare [pooled regression](global.md) on the same cutoffs. |
| AutoGluon TimeSeriesPredictor | Choose the horizon, fit a [Predictor](predictor.md) and save it for use on new observations. |

For a minimal baseline, install `.[forecast]` from the repository root
and run the following on the included daily data.

```python
from falak_ml import forecast

models = {
    "weekly": forecast.seasonal(7),
    "direct": forecast.regression(strategy="direct"),
    "stacked": forecast.regression(strategy="stacked"),
}
result = forecast.run(
    "examples/daily.csv",
    models,
    horizon=7,
    windows=10,
    step=7,
    ensemble=False,
    select=False,
    direction_penalty=2,
)
print(result.leaderboard)
print(result.future[["unique_id", "ds", "model", "prediction"]])
```

On the included data each model scores 140 forecasts from two
series, ten windows and seven leads. The future table has 42 rows.
Only the last historical window has enough errors for 90% intervals.
Here a wrong direction costs two extra target units. Remove
`direction_penalty` to rank by MAE alone.
Compare the three predictors and a [learned combination](../src/falak_ml/forecast/stack.py)
using the [balanced score](../src/falak_ml/forecast/ranking.py).

```python
comparison = forecast.stack(result)
print(comparison.leaderboard[["model", "score", "mae", "direction_accuracy"]])
```

On this example, `stacked` is a single regression with lead as a feature.
It scored 94.21 out of 100 with MAE 3.89. The learned combination, `stack`,
scored 94.05 with MAE 3.94. Keep a later period to check whether that small
difference persists.


To see how much the weekly baseline relies on the last seven observations,
repeat each decision after replacing those observations with the preceding
value. A positive `delta_mae` means the replacement increased error.

```python
audit = forecast.explain(
    "examples/daily.csv",
    {"weekly": models["weekly"]},
    horizon=7,
    windows=10,
    step=7,
    lag_groups={"last week": list(range(1, 8))},
    live=True,
)
print(audit.importance[["horizon", "delta_mae", "delta_miss_rate"]])
```

Inspect `audit.future` for changes to the next week's forecasts. Those
rows have no outcomes yet. See [paired refits](explain.md) for the effect
of shifting a promotion schedule.

## Find a Darts TimeSeries operation

[Components](components.md) holds what a Darts `TimeSeries` holds. In this
table `ts` and `other` are Darts series, and `c` and `d` are `Components`.
Operations with the same name in both libraries are left out: `cumsum`,
`diff`, `drop_after`, `drop_before`, `head`, `map`, `resample`, `shape`,
`slice_n_points_after`, `split_after`, `split_before`, `tail`,
`with_values` and the summaries `mean` to `skew`.

| Darts | Falak |
| --- | --- |
| `TimeSeries.from_dataframe(wide)`, `ts.to_dataframe()` | `Components.from_wide(wide)`, `c.to_wide()` |
| `TimeSeries.from_group_dataframe(long, ...)` | `Components.from_frame(long)` for IDs with the same dates |
| `TimeSeries.from_times_and_values(times, values)` | `Components(values, dates=times)` |
| `ts.values()`, `ts.all_values()` | `c.to_array()`, always with three axes |
| `ts.time_index`, `ts.components`, `ts.start_time()` | `c.dates`, `c.components`, `c.dates[0]` |
| `ts[3:9]`, `ts["a"]`, `ts[["a", "b"]]` | The same |
| `ts.slice(start, end)`, `ts[start:end]` | `c[start:end]`, both ends included |
| `ts.shift(3)` | `c.shift(3)`, or `freq="B"` to name the calendar |
| `slice_intersect([ts, other])`, `ts.slice_intersect(other)` | `c.align(d, on="time")` |
| `ts.append(other)`, `other.prepend(ts)` | `Components.concat([c, d])` |
| `ts.append_values(values)` | `Components.concat([c, Components(values, dates=..., components=c.components)])` |
| `ts.stack(other)`, `concatenate(..., axis=1)` | `Components.concat([c, d], axis="component")` |
| `ts + other`, `-ts`, `abs(ts)`, `ts**2`, `round(ts, 1)` | The same. Different dates raise an error instead of pairing by position |
| `ts > 5` | `c.to_array() > 5` |
| `ts.sum(axis=1)`, `ts.quantile(0.9)` | `c.sum(axis="component")`, `c.quantile(0.9)` |
| `ts.with_columns_renamed("a", "b")`, `ts.drop_columns("a")` | `c.rename({"a": "b"})`, `c.drop(["a"])` |
| `ts.window_transform({"function": "mean", "mode": "rolling", "window": 7, "min_periods": 7}).strip()` | `c.rolling(7)`, also [expanding and ewm](component-rolling.md) |
| `ts.gaps()`, `ts.longest_contiguous_slice()`, `extract_subseries(ts)`, `fill_missing_values(ts)` | `gap_summary` and `split_gaps` on the [long rows](components.md#fill-a-table-that-has-gaps) |
| `ts.with_hierarchy(tree)`, `ts.top_level_component` | [`ComponentHierarchy(c, tree)`](component-hierarchy.md), `.top` |
| `ts.static_covariates` | `Components.from_wide(wide, static=table)`, `c.static` |
| `ts.add_datetime_attribute("month")`, `ts.add_holidays("US")` | [`time_features`](time-features.md), `holiday_features` on the long rows |
| `Pipeline([InvertibleMapper(...), Diff(...), Scaler()])` | [`fit_component_pipeline`](component-pipeline.md) |
| `ts.to_pickle(path)`, `ts.data_array()` | `c.save(path)`, `c.to_xarray()` |
| `ts.plot()` | `c.to_wide().plot()` |
| A `RangeIndex` | [`StepIndex`](step-index.md) turns steps into dates and back |

These have no counterpart: missing values inside a series, centered windows,
`with_metadata`, `to_json`, a reduced precision with `astype` and joining
along time while ignoring the dates.

## Choose the matching workflow

| What you use | Where to start |
| --- | --- |
| Several series | [Panel inputs](forecast-panel.md), [unequal histories](staggered.md), [mixed frequencies](mixed.md), [multicomponent data](components.md) |
| Covariates and timestamps | [Release times](forecast-exogenous.md), [future rows](future.md), [calendar lags](calendar-lags.md), [horizon features](horizon-features.md) |
| Feature engineering | [Grouped lags](lag-groups.md), [target transforms](transforms.md), [fold preprocessing](preprocessing.md) |
| Local forecasts | [Statistical models](statistical.md), [seasonality](seasonality.md), [harmonic regression](harmonic.md), [trend and holiday effects](decomposable.md) |
| Global forecasts | [Direct and recursive regression](regression.md), [Polars](polars-run.md), [neural panels](neural-panel.md) |
| Model selection | [Predictor](predictor.md), [presets](search-presets.md), [tuning](tuning.md), [ensembles](stack.md) |
| Pretrained checkpoints | [Model catalog](forecast-catalog.md#pretrained-models) and [adaptation](adapt.md) |
| Prediction distributions | [Quantiles](probability.md), [joint samples](joint.md), [asymmetric intervals](asymmetric.md), [reconciliation](sample_hierarchy.md) |
| Refreshing models | [Updates](online.md), [transfer](transfer.md), [backtests](regression-cv.md), [persistence](persistence.md) |
| Diagnostics | [Forecast perturbations](explain.md), [Shapley values](shapley.md), [trained anomaly detectors](anomaly_detectors.md) |
| Deployment | [Dask](distributed-fit.md), [Ray](ray.md), [Spark](spark.md) and [serving](serving.md) |

## Check the result before switching

1. Verify that predictions use the same series, origin, date and horizon.
   Compare by key after sorting. Row order alone can hide missing dates.
2. Start with a seasonal baseline, then compare matched estimators using
   the same lags, scaling and refit schedule.
3. Reserve the last dates for a single final comparison. Assess the
   [size and direction of errors](ranking.md) together with interval
   coverage. Report timing on the same machine and input data.
4. Reload a saved fit in a clean process and repeat the next forecast.
   Verify predictions after one batch of updates as well.
