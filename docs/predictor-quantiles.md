# Compare calibrated point forecasts and native distributions

A sales forecast may need both an order quantity and a range of likely
demand. Use `Predictor.fit_quantiles` to compare models that supply quantiles,
models that simulate paths, and ordinary point models on the same dates.
The returned `AutoQuantiles` result is independent of any existing point fit.

```python
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from falak_ml import forecast

day = np.arange(52)
sales = pd.DataFrame({
    "unique_id": "east",
    "ds": pd.date_range("2025-01-01", periods=len(day)),
    "y": 80 + day // 5 + 10 * (day % 7 == 5),
})
train = sales.iloc[:-2]
tree = dict(
    estimator=ExtraTreesRegressor(n_estimators=8, random_state=1),
    lags=(1, 7),
    windows=(),
)
predictor = forecast.Predictor(2, metric="rmse", direction_penalty=2)
result = predictor.fit_quantiles(
    train,
    models={
        "native": forecast.forest_quantiles(**tree),
        "paths": forecast.forest_samples(samples=32, **tree),
    },
    point_models={"week": forecast.seasonal(7)},
    calibration_windows=9,
    windows=3,
    rank_by="point",
)
print(result.leaderboard[["model", "loss", "pinball", "wql"]])
assert result.model_best == result.leaderboard.iloc[0].model
assert len(result.predict()) == 2
assert len(result.predict_quantiles(model="week")) == 6
print(result.evaluate(sales.iloc[-2:]))
```

Here the winner minimizes median RMSE plus twice the fraction of wrong
directions. The direction compares each forecast and outcome with the
last available value at its origin. Any horizon weights also apply.
For distribution quality, the default `rank_by="quantile"` orders candidates
by pooled pinball loss, or by series WQL with `average="macro"`.
The optional rolling blend always fits distribution loss. Both rankings
include that blend when it is available.

Point recipes need extra history. At each validation origin, Falak uses
earlier forecasts to estimate signed errors by lead. Only outcomes
released strictly before the origin enter calibration. Leave enough
time for delayed reports and enough training history before the earliest
calibration origin. Use `models={}` to compare only calibrated point recipes.
The same `point_models` and `calibration_windows` options work in
`forecast.auto_quantiles`.

## Start with fast local benchmarks

Use `preset="local"` to compare six forecasts using only the target history
of each series. The naive and average methods each run with and without
a seven-step season. NPTS uses past values to form a forecast distribution.
Kernel NPTS weights them by calendar similarity. Both compute quantiles
without simulating paths.

```python
west = train.iloc[14:].assign(unique_id="west")
stores = pd.concat([train, west], ignore_index=True)
local = predictor.fit_quantiles(stores, preset="local", windows=3)
print(local.leaderboard)
print(local.predict_quantiles())
```

The stores share a last date. Each retains its own earlier sales records.
For a different cycle, pass a named mapping to `models` with, for example,
`forecast.baseline_quantiles("seasonal_average", period=12,
quantiles=(0.1, 0.5, 0.9))` for monthly data on a monthly predictor.

## Fit statistical distributions

Use `preset="statistical"` to compare ARIMA, AutoARIMA, Theta, a local
Kalman trend and ETS. Each series gets its own fit at each origin.
AutoARIMA selects its order on a seven-step validation tail, so even the
shortest series needs enough older observations for that extra fit.

```python
statistical = predictor.fit_quantiles(stores, preset="statistical", windows=2)
print(statistical.leaderboard)
print(statistical.predict_quantiles(models=["theta", "ets"]))
```

The preset uses analytic quantiles for ARIMA, AutoARIMA, Theta and
Kalman trends.
ETS simulates paths and then takes their quantiles. For a custom shortlist
or a seasonal model, pass a mapping of [supported recipes](auto-quantiles.md)
to `models` instead of selecting a preset.

## Pool sales counts

When targets are nonnegative integers, use `preset="counts"` to compare
Poisson, hurdle and negative binomial regressions. Each model pools examples
from both stores, including the older records at the east store. The hurdle
model estimates the chance of a sale separately from the number of units
sold on a day with sales.

```python
counts = predictor.fit_quantiles(stores, preset="counts", windows=2)
print(counts.leaderboard)
print(counts.predict_quantiles(models=["poisson", "hurdle"]))
```

Each candidate returns integer quantiles. A weighted ensemble can return
fractional counts. Choose an individual model when planning in whole units.

## Plan inventory with intermittent demand

Compare Croston's method with a renewal process on sales that include
zero-demand days. The direct recipe must supply each requested quantile.
Falak computes the same levels from the simulated paths.

```python
sparse = stores.assign(y=np.where(stores.index % 5 == 0, stores.y, 0))
stock = predictor.fit_quantiles(
    sparse,
    models={
        "croston": forecast.intermittent_quantiles(),
        "renewal": forecast.intermittent_samples(num_samples=128, seed=7),
    },
    quantiles=(0.05, 0.5, 0.95),
    windows=2,
)
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "inventory.falak"
    stock.save(path)
    saved = forecast.AutoQuantiles.load(path)
    print(saved.predict_quantiles(sparse))
```

## Compare a shortlist on the same dates

Use `models=` to request several candidates in one call. When you supply
new history, Falak runs each required recipe once, even when the ensemble
and one of its inputs are both on the list. A single recipe can run
without the other candidates. Prediction rows follow the requested order.

```python
shortlist = ["quantile_ensemble", "week"]
forecasts = result.predict_quantiles(models=shortlist)
assert forecasts.model.unique().tolist() == shortlist
print(result.validation_scores(models=shortlist, by=("horizon",)))
holdout = sales.iloc[-2:]
print(result.evaluate(holdout, models=shortlist, by=("horizon",)))
next_medians = result.predict(sales, models=shortlist)
assert next_medians.model.unique().tolist() == shortlist
```

`validation_predictions()` returns forecasts made at past origins using
the blend weights available then. It excludes labels unreleased at the
selection cutoff. `predictions(holdout)` matches the saved forecast to
later outcomes by series and date. Both methods and their score tables
include all candidates by default. You can group scores by `horizon`,
`unique_id` or both. Score tables keep the original ranking objective,
including the direction penalty and lead weights.

## Set a search budget and watch the scores

Put fast candidates first when time is tight. Falak tries native
models in mapping order, then the calibrated point models. Here the
callback logs the pinball loss of each completed trial.

```python
def report(name, scores, progress):
    loss = scores["pinball"] if scores is not None else "failed"
    print(name, loss, progress.completed, progress.elapsed)


limited = predictor.fit_quantiles(
    train,
    models={"native": forecast.forest_quantiles(**tree)},
    point_models={"day": forecast.seasonal(1), "week": forecast.seasonal(7)},
    windows=2,
    time_limit=30,
    patience=1,
    on_candidate=report,
)
print(limited.search.stopped_by, limited.skipped_models)
```

The clock starts after data loading. Falak checks the limit in seconds
between candidates. Each trial can finish all folds and issue its live
forecast, so a slow model can overrun the budget. The final ensemble is
outside the budget. A failed trial under `on_error="skip"` consumes time
and appears in `failed_models()`. It does not use up patience.

Patience counts consecutive completed trials that fail to improve the
best score. With `rank_by="point"`, it uses the predictor's median
ranking rule, including any direction penalty. Otherwise it uses the
same pinball loss or series WQL as the leaderboard. In both cases only
released outcomes count. The callback receives a copy of each trial's
scores or `None` for a failed trial. Callback errors propagate.

Saving preserves the search report and the names of candidates that
never ran. Refresh compares only successful recipes again, without the
previous limits or callback. For a fresh search across all candidates,
call `fit_quantiles` again.

## Fit data with gaps, new and stopped series

`fit_quantiles` reads data by the rules of its predictor. Set
[`max_gap`](calendar-gaps.md) to fill short gaps,
[`min_history`](short-items.md) to leave new series out of training and
[`keep_ended`](ended-series.md) to learn from series that stopped. Whole
numbers work in place of dates with [`freq=1`](step-index.md).

```python
gappy = train.drop(index=5)
patient = forecast.Predictor(horizon=2, max_gap=1)
filled = patient.fit_quantiles(gappy, preset="local", windows=2)
assert filled.validation["ds"].nunique() == 4
```

Filled values never count as outcomes. `refresh` and `predict_quantiles`
apply the same options to new data. `advance` does not support them. A saved
result with these options needs `trusted=True` when you load it.

## Use all available history for a new store

The west store opened twelve days later. Both stores report through
the same day. Each needs a regular series from its own start, with
enough observations for the first validation and calibration windows.
Pooled regressions and forests can use the older store's early sales
without filling in dates before the newer store opened.

```python
stores = pd.concat(
    [train, train.iloc[12:].assign(unique_id="west")], ignore_index=True
)
mixed = predictor.fit_quantiles(
    stores, {"native": forecast.forest_quantiles(**tree)}, windows=2
)
assert mixed.future.groupby("unique_id").n_train.first().to_dict() == {
    "east": 50, "west": 38,
}
```

At each origin, all series share a training cutoff that respects
publication delays. `n_train` counts the rows available to the model
for each series after applying that cutoff and any `max_history` limit.
Supply future known inputs for every store. Custom models must handle
different history lengths. The same rules apply to
`forecast.auto_quantiles` and `forecast.probabilistic`.

## Replay the forecast and update the competition

```python
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "sales.falak"
    result.save(path)
    saved = forecast.AutoQuantiles.load(path)

pd.testing.assert_frame_equal(saved.predict_quantiles(), result.future)
next_issue = saved.predict_quantiles(sales)
updated = saved.advance(sales)
assert updated.validation.origin.max() == saved.future.origin.iloc[0]
print(updated.model_best, updated.predict())
```

With no data, prediction returns the saved forecast. Passing a complete
updated history issues a forecast using the selected recipe. To inspect any
candidate, pass `model=` with a name from `model_names`. Median prediction
and point ranking need level 0.5.

Use `advance` when the same series gain exactly one validation step of new
observations. Pass the full history. Here the step equals the horizon, so
the previously issued candidate forecasts become the newest validation
window. Falak drops the oldest window and fits each surviving recipe for
the new forecast. With overlapping or skipped windows, Falak also evaluates
one new validation origin. Calibrated point models still need earlier fits
for their calibration errors.

The leaderboard and blend weights are recomputed over the rolling windows.
To assess the blend as originally issued, use
`saved.predictions(sales.iloc[-2:])` before updating. Use
`saved.refresh(sales)` for other batch sizes or corrections. It reruns
all validation windows. An advance checks saved outcomes, training spans
and reference values, but the archive does not retain every historical
observation or feature. Both methods return a new result and omit the
original search budget and callback.

By default a candidate error stops selection. Use `on_error="skip"` to
exclude failed candidates from every validation window and the future
forecast. Inspect `result.failed_models()` for the details. Saving and
refreshing retain these failure records. If every model fails, selection
raises. Built-in recipes such as the ones above are saved as numbers and
settings. [Other models](persistence.md#save-any-model) are saved as Python objects.

## Deploy only the recipes you need

Keep the original competition for review and save a smaller selection for
production. This is useful when a comparison model is large or needs
packages that are missing in production.
`compact()` keeps the winner by default. Specify a name or shortlist to
deploy different candidates.

```python
production = result.compact(["native", "week"])
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "production.falak"
    production.save(path)
    deployed = forecast.AutoQuantiles.load(path)
assert deployed.model_names == ("native", "week")
print(deployed.advance(sales).predict())
```

Falak ranks the retained models using the same validation rows, objective
and tie order. A requested blend keeps every input, even those with zero
weight today. When you leave the blend out, future updates compare only
the retained models. The copy omits search and failure reports. Every
retained recipe must support saving for the archive to be portable.

## Weight training rows and choose inputs by lead

Suppose recent orders matter more to the fit. Tomorrow's promotion is
confirmed, while the price list is available for the second day. Give
each lead only its confirmed feature. The other future cells can be empty.

```python
orders = sales.assign(
    weight=np.where(day >= 30, 3.0, 1.0),
    promotion=day % 7 == 5,
    price=5.0 + day % 3,
    known_at=pd.Timestamp("2024-12-01"),
)
orders["promotion"] = orders.promotion.astype(float)
orders.loc[50:, ["y", "weight"]] = np.nan
orders.loc[50, "price"] = np.nan
orders.loc[51, "promotion"] = np.nan

weighted = forecast.Predictor(
    2,
    sample_weight="weight",
    known=("promotion", "price"),
    known_by_horizon={1: ("promotion",), 2: ("price",)},
)
distribution = weighted.fit_quantiles(
    orders,
    models={"direct": forecast.quantile_regression(strategy="direct")},
    windows=2,
    ensemble=False,
)
assert len(distribution.predict_quantiles()) == 6
```

The sample weight belongs to the target row used in each regression fit.
Use `horizon_weight` to change the contributions of leads to point scoring.
The same training inputs apply during validation, calibration, prediction
and refresh. Saving the result preserves the column names and lead choices.
Supply the corresponding columns when passing new history.

Direct and stacked `quantile_regression`, `forest_quantiles`, calibrated
`regression` recipes and the count quantiles, including `preset="counts"`,
support both settings. Recursive `quantile_regression`, `forest_samples`,
count samples and calibrated recursive regressions support weights alone.
At each origin recursive quantile regressors use the target row's weight
for every one-step fit. Simulated paths then contribute equally to the
later forecast quantiles.
The estimator must accept `sample_weight`. Other recipes report an error
under the selected `on_error` policy.

In a forest, weights affect both tree fitting and the probability of a
target within its leaf. A row with weight three contributes three times as
much probability as a row with weight one in the same leaf. Each tree
still gets an equal vote. Zero-weight targets are excluded from fitting
and sampling. Their observed values remain available as lags.
