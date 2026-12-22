# Inspect the training rows behind each Polars forecast

Use `polars_cv(..., fitted=True)` to compare training residuals with forecast
errors at successive cutoffs. The default call still returns one Polars frame
of historical forecasts. Collecting training predictions takes extra memory
and calls each estimator's `predict` method on its training features.

```python
import polars as pl
from falak_ml import forecast

panel = pl.DataFrame({
    "unique_id": ["shop"] * 40,
    "ds": range(40),
    "y": [20 + day % 7 + day // 10 for day in range(40)],
})
result = forecast.polars_cv(
    panel.lazy(), freq=1, horizon=2, windows=4, refit=2, fitted=True,
)
print(result.fitted.group_by("fold_origin", "horizon").agg(
    (pl.col("actual") - pl.col("prediction")).abs().mean().alias("train_mae")
).sort("fold_origin", "horizon"))
print(result.predictions.group_by("origin", "horizon").agg(
    (pl.col("y") - pl.col("prediction")).abs().mean().alias("test_mae")
).sort("origin", "horizon"))
assert result.fitted["fold_origin"].unique().sort().to_list() == [32, 36]
assert result.predictions["origin"].n_unique() == 4
```

In `result.fitted`, `fold_origin` is the first unobserved timestamp at that fit.
Only labels released strictly before it enter the training set. A row's own
`origin` is its historical feature cutoff and `ds` is the target timestamp.
The same historical row can appear again after a refit. With `refit=False`
only the first fit contributes training rows.

Fitted values use the original target units. Recursive models have one-step
training rows. Direct and stacked models report the requested leads, including
any validation gap. As with `fitted_values()`, inverse differencing requires
observed historical anchors. Prediction callbacks affect held-out forecasts
only. Use `result.predictions` for comparing models on unseen data.

## Compare residual scales between refits

Call `result.fitted_values()` to select leads or add Gaussian bands to the
saved training predictions. This works with both `polars_cv` and
`categorical_polars_cv` and does not run the estimators again.

```python
bands = result.fitted_values(horizon=[2], levels=[0.9, 0.5])
print(bands.select(
    "fold_origin", "model", "unique_id", "horizon", "level",
    "n_residuals", "residual_scale",
).unique().sort("fold_origin", "level"))
```

Each fit uses only its own training residuals, grouped by model, series and
lead. These bands describe the spread around fitted values. Use held-out
forecast errors to calibrate prediction intervals.
