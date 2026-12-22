# Reuse one Polars training table

Use `preprocess_polars` when trying several estimators on one fixed history.
It builds the lag features, applies target transformations and aligns each
training label and weight to its forecast origin once. Each call to `fit`
trains fresh copies of your estimators on the same batches.

```python
import polars as pl
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from falak_ml import forecast

data = pl.DataFrame(
    {
        "unique_id": ["store"] * 60,
        "ds": range(60),
        "y": [10 + step // 7 + 3 * (step % 7 == 0) for step in range(60)],
        "importance": [1.0] * 40 + [2.0] * 20,
    }
)
prepared = forecast.preprocess_polars(
    data.lazy(), freq=1, horizon=[1, 7], lags=[1, 7],
    rolling=[7], sample_weight="importance",
)
rows = prepared.to_frame()
print(rows.group_by("horizon").len().sort("horizon"))
print(prepared.feature_names)

baseline = prepared.fit()
comparison = prepared.fit(
    {
        "regularized": Ridge(alpha=10),
        "trees": ExtraTreesRegressor(n_estimators=24, random_state=0),
    },
    fitted=True,
)
assert baseline.predict().height == 2
assert comparison.predict().height == 4
print(comparison.predict())
print(comparison.fitted_values().head())
print(prepared.fitted_values(baseline).head())
```

Use `prepared.fitted_values(baseline)` to reconstruct in-sample predictions
on demand without keeping the fitted rows in the deployed model. This needs
the original preparation and an unchanged model fitted from it. It applies
the same inverse transformations and `keep_last_n` limit as `fitted=True`.
These training diagnostics cannot measure held-out performance.

In `to_frame()`, `origin` is the first forecast date, `ds` is the target
date and `horizon` counts from one. To inspect the exact inputs for lead
seven in this example, select the columns in estimator order.

```python
batch = rows.filter(pl.col("horizon") == 7)
features = batch.select(prepared.feature_names).to_numpy()
labels = batch["y"].to_numpy()
weights = batch[prepared.sample_weight].to_numpy()
assert len(features) == len(labels) == len(weights) > 0
```

The `y` column is on the training scale, including any differencing,
logarithm or scaling. Predictions and retained fitted values use the original
units. Direct models use separate batches per lead. A stacked model trains
on the combined rows with `horizon` as an input. Differencing can require
intermediate leads to reconstruct the requested forecasts. A recursive model
trains only on lead one.

This cache holds all training batches in memory. For a single fit,
`fit_polars` can stream direct batches one at a time. For rolling evaluation,
use `polars_cv` to recompute the eligible examples and transformations at each
refit. Reusing today's table for earlier validation dates can leak information.

See [per-model fitting options](polars-fit-options.md) for routing additional
settings to custom estimators.

## Replay recursive forecasts in sample

A recursive model learns one step at a time. To see how errors accumulate,
replay several steps from each eligible training origin with the same fitted
estimators. The replay uses previous predictions as inputs.

```python
prepared = forecast.preprocess_polars(
    data, freq=1, horizon=3, strategy="recursive", lags=[1, 7]
)
model = prepared.fit({"ridge": Ridge()})
replay = prepared.fitted_values(model, steps=3)
assert set(replay["horizon"]) == {1, 2, 3}
```

Each path keeps the original issue time as its publication cutoff. A path ends
when the training dates run out or a required future input was unavailable at
issue time. Grouped features require a complete cohort. The replay recomputes
features for every origin and can take time on long histories.

These predictions describe the training sample. The estimators have seen
later targets. Use `polars_cv` to measure performance on held-out dates.
