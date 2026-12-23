# Estimate quantiles from held-out point errors

A model that only returns a point forecast can still answer questions such
as how many deliveries to plan for on a busy day. Use
`forecast.gaussian_quantiles` to turn earlier forecast errors into a normal
distribution for each series and model. First score the resulting quantiles
at past forecast origins. Then use the same procedure for the next forecast.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

rng = np.random.default_rng(7)
days = pd.date_range("2025-01-01", periods=100)
data = pd.DataFrame({
    "ds": days,
    "y": 100 + (days.day_of_week < 5) * 25 + rng.normal(0, 4, len(days)),
})
run = forecast.run(
    data, {"ridge": forecast.regression()}, horizon=3, windows=12
)
replay = forecast.gaussian_quantiles(run.backtest, min_count=9)
assert (replay.calibration_end < replay.origin).all()
print(forecast.distribution_scores(replay))

future = forecast.gaussian_quantiles(run.backtest, run.future, min_count=9)
high = future.loc[future["quantile"] == 0.95]
print(high[["model", "ds", "raw_prediction", "prediction", "n_calibration"]])
```

## Read the output

Each `prediction` equals the original `raw_prediction` plus the standard
normal quantile times `scale`. The median equals the point prediction.
`residual_scale` is the root mean squared error across released backtest rows
for that model and series. `scale` multiplies it by the square root of
`horizon + bridge`. The bridge counts missing recent periods due to reporting
delays and defaults to zero.

The estimate pools all supplied horizons. For a random-walk error model,
consider using one-step errors alone by passing
`run.backtest.loc[run.backtest.horizon == 1]` as the first argument.
Pooling horizons can count the same realized value more than once and
produce overly wide intervals. Check empirical coverage and pinball loss
on the replay. The Gaussian approximation assumes symmetric errors, can
produce negative forecasts and provides no joint paths or coverage guarantee.

## Keep labels in chronological order

Only forecast errors with `available_at < origin` contribute to a forecast.
`n_calibration` counts these errors and `calibration_end` reports the latest
release used. With only `history`, the function skips early rows until each
series and model reaches `min_count`. With explicit `targets`, every row
must be estimable. Supply genuine out-of-sample predictions, including
original release dates for delayed observations.

For new series with zero released validation errors, supply a regular
`past` table containing `unique_id`, `ds`, `y` and optional `available_at`.
Set `freq` for non-daily calendars. All observations in this table must have
been released before the earliest target origin. The fallback uses the root
mean square of consecutive differences or a unit scale for a singleton.
`scale_source` distinguishes `validation`, `differences` and `unit`.
A model must occur in the validation history. A series with some validation
errors but fewer than `min_count` still requires more evidence.

## Reference check

The scale and quantile formulas adapt the
[AutoGluon 1.6.4 tabular model](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/autogluon_tabular/mlforecast.py).
For two calibrated series and two new series, the largest absolute difference
from its quantile routine across 36 forecasts was below `4e-15` with no
reporting delay. Falak adds per-origin release checks, separate scales by
model, explicit bridge lengths and the audit columns above.
