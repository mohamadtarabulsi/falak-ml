# Inspect training errors in Polars

Set `fitted=True` to keep the predictions each estimator makes on its own
training rows. Use them to compare residuals by series or horizon. They are
not forecasts: the estimator has already learned from the actual values that
it is compared with, so its errors are usually smaller. The rolling backtest
gives the errors on days that no model has seen.

```python
import polars as pl
from falak_ml import forecast

history = pl.DataFrame({"ds": range(40), "y": [i * i + 1 for i in range(40)]})
run = forecast.polars_run(
    history,
    horizon=3,
    freq=1,
    windows=4,
    lags=[1, 7],
    scale=True,
    differences=1,
    fitted=True,
)
training = run.fitted.fitted_values()
residuals = training.with_columns(
    residual=pl.col("actual") - pl.col("prediction")
)
print(residuals.head())
print(residuals["residual"].abs().mean())  # 0.73, training error
print(run.leaderboard["mae"].min())  # 1.89, backtest error
```

For a single fit use `forecast.fit_polars(..., fitted=True).fitted_values()`.
The returned Polars frame contains `unique_id`, target date `ds`, first forecast
date `origin`, `horizon`, `model`, `actual` and `prediction`. Values use the
original target units, including after local scaling, differencing and
`log1p`. These are raw model predictions before prediction callbacks.

- Recursive models train on one-step targets. Direct and stacked models
  report the requested leads. Each eligible row appears once per model,
  including training rows with zero weight.
- Differenced predictions accumulate along each path from historical
  observations available strictly before its origin. If a required anchor
  or intermediate training prediction is missing, the path ends there.
- Retention costs memory proportional to the training predictions. It
  defaults to off. Rolling runs keep these rows for the final fit only.
  Updating or replacing history leaves this training snapshot unchanged.
  Subsetting filters it by series. Transferred models and saved archives
  omit the snapshot.

## Compare residual spread at the same lead

Pass an integer to keep leads through that horizon or a list to select exact
leads. Filtering happens after restoring target units, so selecting lead 3
still uses the intermediate predictions required by differencing.

```python
bands = run.fitted.fitted_values(horizon=[3], levels=[0.9, 0.5])
fields = ["origin", "actual", "prediction", "level", "lower", "upper"]
print(bands.select(fields).tail(4))
```

Each prediction gets one row per requested coverage level. The Gaussian
bands use the sample standard deviation of retained residuals within each
series, model and lead. Check `n_residuals` and `residual_scale` to see the
sample size and scale. Fewer than two residuals give null bounds. All
retained rows contribute equally, including rows with zero training weight.

For a recursive model fitted from prepared batches, use
`prepared.fitted_values(model, steps=3, horizon=[3], levels=[0.9])` to
replay the third step. These bands describe training errors under a normal
approximation. For future predictions, use
[rolling calibration](polars-calibration.md) on held-out observations.
