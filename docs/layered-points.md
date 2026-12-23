# Compare a two-stage ensemble on held-out forecasts

Use `layered_ensemble` to test whether another layer of blending helps your
models. It can learn different combinations for nearby and distant horizons.
Start with rolling forecasts from a [run](forecasting.md) or a fitted
[Predictor](predictor.md) that retains validation predictions.

```python
from falak_ml import forecast

models = {
    "last": forecast.seasonal(1),
    "weekly": forecast.seasonal(7),
    "ridge": forecast.model("ridge", strategy="direct"),
}
run = forecast.run(
    "examples/daily.csv", models, horizon=2, windows=12, level=None
)
result = forecast.layered_ensemble(
    run, selection_windows=3, test_windows=2, by=("horizon",)
)
print(result.counts)
print(result.leaderboard[["model", "selection_mae", "mae"]])
print(result.weights.query("stage == 2 and votes > 0"))
print(result.future)
assert result.apply(run.future).equals(result.future)
```

## Read the leaderboard

Each column compares the same forecast dates and series across all models.

1. **Training.** Earlier windows fit a greedy convex blend and a standardized
   ridge correction to the mean forecast. Ridge learns from the differences
   between each prediction and the last observed target, with every series
   [divided by its own size](stack.md). The mean and median also enter the
   next stage as fixed alternatives.
2. **Selection.** The next three origins choose greedy votes across the base
   candidates and the four first-stage forecasts. The `selection_mae` column
   measures error on this block. For the final `layered` row this is the
   error on the data used to pick its weights.
3. **Test.** The last two origins yield `mae` in the original target units.
   The leaderboard ranks models on this block. Inspect `result.backtest` for
   individual errors. Both layers stay frozen through test and live forecasts.

Only complete origins with every target released strictly before the next
stage enter a block. Test labels must be released before the live forecast.
`counts` reports retained rows per group. The default `min_samples=2` applies
to training and selection separately. Increase the number or spacing of
origins if overlapping windows or delayed releases leave too little evidence.
Use more test windows for a stable comparison.

Choose the candidate list and training recipes before examining test outcomes.
If you tuned or pruned the candidates on these windows, reserve additional
untouched dates for the final comparison.

## Reuse a blend

Pass `by=()` to pool all series and horizons or
`by=("unique_id", "horizon")` to fit a separate blend for each pair. Set
`metric` to the desired loss or `direction=True` to prioritize direction in
greedy selection and ranking. Set `ensemble_size` to cap votes per stage.

You can supply several aligned runs or one fitted Predictor. For a Predictor
with known inputs, use `forecast.layered_ensemble(predictor, future=plans)`.
Use `candidates` to specify individual model names in tie-break order.
To reuse the frozen blend in memory, pass fresh point forecast frames from
the same candidates to `result.apply(*frames)`. Supply a single origin at or
after the test cutoff, with only groups seen during training. The blend does
not save base models. For interval forecasts, see [layered quantiles](layered.md).

## Save a fitted ensemble

Save the blend once and reload it to combine fresh forecasts without
repeating selection. This example uses the original forecasts to verify
that reloading preserves the result.

```python
result.save("points.falak")
restored = forecast.LayeredEnsemble.load("points.falak")
assert restored.apply(run.future).equals(result.future)
assert restored.leaderboard.equals(result.leaderboard)
```

The archive stores the ridge coefficients, scaling statistics, series sizes,
votes, grouping rules and forecast tables needed to reproduce the reports. It
omits target values that were still unavailable at the live origin. Treat
the file as sensitive because it includes released historical outcomes.
The versioned JSON payload is limited to 64 MiB. Its checksum detects
accidental corruption. Load files from a trusted source.
