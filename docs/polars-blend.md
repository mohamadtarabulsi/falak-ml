# Combine Polars forecasts using past results

Start with two or more models in a [Polars run](polars-run.md).
Call `blend()` to see how a combination would have performed as results
arrived. The original models and their forecasts stay unchanged. Runs with
[categorical columns](polars-categories.md#compare-models-and-deploy-a-blend)
blend, save and reload the same way.

```python
import polars as pl
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from falak_ml import forecast

sales = pl.DataFrame(
    {
        "unique_id": ["store"] * 100,
        "ds": range(100),
        "y": [50 + t // 3 + 8 * (t % 7 < 2) for t in range(100)],
    }
)
run = forecast.polars_run(
    sales,
    {
        "ridge": Ridge(),
        "trees": ExtraTreesRegressor(n_estimators=20, random_state=7),
    },
    freq=1,
    horizon=[1, 3],
    windows=12,
    step=1,
    direction_penalty=2,
)
result = run.blend(levels=[0.5, 0.8])
print(result.leaderboard.select("model", "n", "mae", "miss_rate", "loss"))
print(result.future.select("ds", "prediction", "level", "lower", "upper"))
print(result.weights.filter(pl.col("origin") == 100))
```

## How the weights change

At every historical and deployment origin, only targets released **before**
that origin are eligible. In `result.weights`, `n_train` counts eligible
forecast rows. When forecasts overlap, one outcome can inform several
leads. Interval levels never multiply the count.

- By default each series and lead starts from the weights of the whole panel
  and moves toward its own as its outcomes arrive. How fast depends on what
  forecast best so far: shared weights, separate weights or a mix. A handful
  of outcomes per series mostly shows luck, so similar series keep sharing.
  See [the rule](algorithms.md#how-much-do-series-share-their-blend-weights).
- With MAE, RMSE or WAPE the largest series decide what is shared. If small
  ones prefer another model and matter as much, rank the run with
  `metric="smape"` or keep separate weights.
- To choose yourself, use `by=["unique_id", "horizon"]` for fully separate
  weights, `by=["horizon"]` to pool series within each lead or `by=()` for
  one set of weights across the entire panel.
- Without enough outcomes the weights are equal. The `cold_start` flag stays
  true until a group has `min_samples` outcomes (default 3). It also stays
  true for WAPE while all eligible actuals are zero. By default such a group
  uses the panel's weights as soon as the panel has enough outcomes.
- Falak then adds one model per round, allowing repeats, and keeps the
  best combination seen in up to `ensemble_size` rounds (default 16).
  A model's weight is its share of the selected rounds.
  Set `ensemble_size=1` to pick a single winner after the cold start.
- Selection and the point leaderboard use the run's
  [ranking policy](polars-ranking.md). In this example each percentage
  point of missed directions adds 0.02 units to MAE. Zero-weight leads
  never affect selection.

Inspect `result.backtest` for each historical forecast.

## Read the intervals

Request `level` or `levels` on `blend()` to estimate intervals from the
blend's own past errors, released before each origin.

- By default the bounds of a series rest on its own errors at that lead and,
  from three of those on, on the errors of the other series. The errors of
  others are first scaled to the usual error of the series. Together they
  count as much as 20 errors of its own, or fewer if there are fewer. See
  [the rule](algorithms.md#which-errors-set-the-intervals-of-a-blend).
- If you pass `by`, each series and lead only uses its own errors. A 90%
  interval then needs nine of them.
- `n_calibration` counts the series' own errors. Bounds stay null until
  there are enough for the level.
- `asymmetric=True` looks at errors above and below separately, for blends
  that lean to one side.

## Use the final weights again

After updating the fitted history, apply the frozen weights to one new
origin. This returns point forecasts and does not train any models.

```python
observed = pl.DataFrame({"unique_id": ["store"], "ds": [100], "y": [84]})
run.fitted.update(observed)
next_points = result.apply(run.fitted.predict())
assert next_points["ds"].to_list() == [101, 103]
print(next_points)
```

Use the same model names and grouping keys. To refresh the weights,
rerun the comparison on the extended history and call `blend()` again.

## Save a predictor and update one series at a time

Use `result.deploy()` to keep the fitted estimators, final weights and
history together. Each call starts at the original forecast cutoff,
even if you updated `run.fitted` before you called `blend()`.
If you requested intervals, a deployment also
keeps the blend's own rolling forecast errors. Updating the history
leaves these calibration scores and the ensemble weights fixed.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

deployed = result.deploy()
with TemporaryDirectory() as folder:
    path = Path(folder) / "sales.falak"
    deployed.save(path)
    restored = forecast.PolarsRun.load_blend(path)

assert restored.origins["origin"].to_list() == [100]
assert restored.predict().equals(result.future)
restored.update(observed)
assert restored.origins["origin"].to_list() == [101]
assert restored.predict(level=0.8)["ds"].to_list() == [101, 103]
print(restored.predict(ids=["store"], horizon=[3]))
```

By default, prediction uses the saved coverage levels. Set
`level=0.8` for a single row per target or `levels=[0.8, 0.5]` for
two rows per target. These overrides apply to one call. To deploy a
point forecaster, omit both arguments from `blend()`.

Each series can receive new observations independently. Series used
together for grouped lags must advance together. For known future
features, build the keys with `restored.make_future_dataframe()`, join
your covariates, then use `restored.get_missing_future(future)` before
`restored.predict(future)`. Prediction callbacks run on each component
before the weighted average.

To [refresh intervals](polars-calibration.md#refresh-intervals-without-refitting)
while keeping the weights and estimators, supply new outcomes to
`recalibrate`. Start from a deployment with intervals enabled. The
new windows use disjoint observations even when the original backtest
had overlapping windows. Here each of five windows covers three dates.

```python
new_sales = pl.DataFrame(
    {"unique_id": ["store"] * 15, "ds": range(100, 115), "y": range(80, 95)}
)
fresh = deployed.recalibrate(new_sales, windows=5)
assert fresh.origins["origin"].to_list() == [115]
assert deployed.origins["origin"].to_list() == [100]
print(fresh.predict())
```

The archive stores numeric coefficients and tree tables for supported
estimators, plus the retained histories and each group's selection counts.
[Any other estimator](persistence.md#save-any-model) is stored as a Python object and
loads with `trusted=True`.

## Transfer to new series

Pool weights across series to forecast a new branch with the same fitted
models. Provide a complete history for each new ID, including any covariates
used during training. The original ensemble stays available.

```python
pooled = run.blend(by=["horizon"], level=0.8).deploy()
history = sales.with_columns(
    unique_id=pl.lit("branch"),
    ds=pl.col("ds") + 20,
)
branch = pooled.transfer(history, windows=5)
assert branch.origins["origin"].to_list() == [120]
print(branch.predict())
```

The new branch supplies its own interval errors. Here the first of five
three-step forecasts starts at 105, after the original model was deployed
at 100. Each window uses the frozen models and weights. Only outcomes
released before 120 contribute to the intervals.

Use at least two windows and a `step` at least as large as the maximum
lead. By default, transfer uses the backtest schedule, raising these two
settings if needed to keep the windows disjoint. The first window must
start on or after deployment. For point forecasts, omit `windows` and
`step`. Series-specific weights cannot transfer to unseen IDs.
