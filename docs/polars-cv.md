# Historical forecasts with Polars

Use `polars_cv` to test a forecast on past dates without fitting a final
model or supplying next month's plans. Install the `columnar` extra and run
from the repository root. This example simulates a one-day reporting gap
before each three-day forecast.

```python
import polars as pl

from falak_ml.forecast import polars_cv

history = polars_cv(
    "examples/daily.csv",
    horizon=3,
    gap=1,
    windows=8,
    step=2,
    level=0.8,
)
print(history.head())
errors = (
    history.filter(pl.col("y").is_not_null())
    .group_by("model", "horizon")
    .agg((pl.col("prediction") - pl.col("y")).abs().mean().alias("mae"))
    .sort("model", "horizon")
)
print(errors)
```

Each row identifies the series, model, forecast `origin`, target date `ds`
and actual lead `horizon`. Falak defines the origin as the first timestamp
outside the training window. On a daily grid with a Monday origin, Sunday
is the last possible training date. A one-day gap skips Monday and
evaluates Tuesday to Thursday, with leads 2 to 4. This differs from
MLForecast's `cutoff`, which marks the end of training.

- Choose an integer horizon or specific leads such as `horizon=[1, 7]`.
  Falak adds `gap` to every lead. By default origins are spaced by the
  largest requested lead before adding the gap. Overlapping windows
  retain separate predictions for the same date.
- Set `refit=False` to train once or `refit=3` to train every third
  window starting with the first. History still advances at every origin.
  By default each window refits. `max_history` limits the lookback.
- Labels need `available_at < origin` for training and calibration.
  The returned `y` is null for labels published at or after the first
  timestamp beyond history. Interval bounds can be null during warm-up.
- Provide historical `known` covariates with `known_at < origin` for each
  requested forecast. Recursive and differenced models also require them
  throughout the gap and on all intermediate dates. Appended future plans
  are optional. They do not enter the historical forecasts.

## Apply a prediction policy

Test a change to a known input and a nonnegative demand constraint on
each rolling window. The synthetic promotion calendar below is published
before the start of history.

```python
sales = pl.read_csv("examples/daily.csv", try_parse_dates=True).with_columns(
    promo=(pl.col("ds").dt.weekday() == 5).cast(pl.Int8),
    known_at=pl.date(2024, 12, 1),
)


def cancel_promotions(features):
    return features.with_columns(promo=pl.lit(0))


def nonnegative(forecasts):
    return forecasts.with_columns(pl.col("prediction").clip(lower_bound=0))


scenario = polars_cv(
    sales,
    horizon=3,
    windows=4,
    strategy="recursive",
    known=("promo",),
    before_predict=cancel_promotions,
    after_predict=nonnegative,
)
print(scenario.head())
```

Each callback receives a Polars DataFrame for one model and one lead,
including any intermediate steps. Return the same columns and row order.
Keep `unique_id`, `ds`, `origin`, `horizon` and `model` unchanged and use
finite numeric values. The first callback sees estimator features. The
second sees `prediction` in original target units. A recursive model
continues from the edited values, in its lags and in any differences. With
`log1p=True`, keep them above −1. In direct and stacked models an edit
changes its own date only. Avoid reading actuals or later releases from
outside the callback. A simulated promotion policy changes the inputs,
while recorded outcomes still reflect the historical promotion policy.

The same callbacks work with [`polars_run` and fitted prediction](polars-run.md).
`polars_run` applies them to validation and future predictions. Pass them
again on each call to `fitted.predict`. Saved estimators omit callbacks.
