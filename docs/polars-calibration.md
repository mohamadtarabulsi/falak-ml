# Save prediction intervals for a Polars forecast

Use `calibrate_polars` to measure errors on a historical tail and keep
those errors with the model. Future calls can change the coverage level
or request selected leads without repeating the backtest. Install the
`columnar` extra.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from falak_ml import forecast


def sales(start, stop):
    return pl.DataFrame(
        {
            "ds": range(start, stop),
            "y": [30 + t // 4 + (t * 3) % 7 for t in range(start, stop)],
        }
    )


model = forecast.calibrate_polars(
    sales(0, 100),
    freq=1,
    horizon=[1, 3],
    strategy="recursive",
    windows=12,
    calibration_window=9,
    level=0.9,
)
print(model.predict().select("ds", "prediction", "lower", "upper"))
assert model.errors.height == 18

with TemporaryDirectory() as folder:
    path = Path(folder) / "sales.falak"
    model.save(path)
    saved = forecast.CalibratedPolars.load(path)

assert saved.predict().equals(model.predict())
saved.update(sales(100, 102))
next_week = saved.predict(horizon=[1, 3, 7], level=0.8)
assert next_week["ds"].to_list() == [102, 104, 108]
assert next_week["n_calibration"].to_list() == [9, 9, 0]
assert next_week["lower"].is_null().to_list() == [False, False, True]
```

## Compare several coverage targets

Use `levels` in place of `level` to request several intervals with one
prediction pass. Each point forecast repeats once per target in request
order. A single target passed as `level` keeps the original schema.

```python
bands = saved.predict(horizon=[1, 3, 7], levels=[0.9, 0.5])
assert bands["level"].to_list() == [0.9, 0.5] * 3
assert bands["n_calibration"].to_list() == [9, 9, 9, 9, 0, 0]

report = forecast.polars_run(
    sales(0, 100), freq=1, horizon=3, windows=12, levels=[0.5, 0.9]
)
print(report.leaderboard.select("model", "level", "n_intervals", "coverage", "mean_width"))
```

`polars_run`, `polars_cv` and `categorical_polars_cv` share the same
released errors across the requested targets. The leaderboard reports
scores separately for each model and level. Wider intervals can require
more observations, so compare `n_intervals` along with coverage and width.

## Choose the calibration split

- `windows` counts forecast origins. The last window ends on the last
  observed date. By default `step` is the largest lead. Smaller values
  are rejected so the windows never share target dates. The example
  reserves 36 ticks for 12 three-tick windows, with the first issue at
  tick 64. Only leads one and three contribute errors.
- The default `refit=True` trains at every window and once at deployment.
  For a lower cost, use a positive integer cadence such as `refit=4`.
  This also fits a final model on available history. Use `refit=False`
  to fit once before the first window and keep those estimator parameters
  during calibration and deployment. Input histories still advance.
  For fixed local scaling, also set
  [`freeze_scale=True`](polars-frozen.md).
- Training labels and lags must be released strictly before each issue.
  Calibration uses only errors whose labels arrived strictly before the
  initial deployment origin. Inspect `model.errors` for target dates,
  release times, origins and absolute errors. `calibration_window` keeps
  the latest releases per estimator, ID and lead.
- Choose the model on earlier data. Reusing the calibration windows to
  choose estimators or settings can bias interval estimates. Check
  coverage on later observations. Even disjoint time windows can have
  correlated errors. Changes in the data and rolling refits can affect
  coverage too.

## Read a forecast

By default, each radius is the absolute error at rank `ceil((n + 1) * level)` in
ascending order, starting at one. The bounds are the point estimate
minus and plus that radius. When the rank exceeds `n_calibration`, the
bounds are null. For example, 90% needs at least nine released errors
per estimator, ID and lead. A higher target of 95% needs at least 19.
[Blends](polars-blend.md#read-the-intervals) need fewer because their series
learn from each other's errors.
The `level` override lasts for a single prediction.

Recursive forecasts can extend to new leads, which have zero evidence
and null bounds. Direct and stacked models require
[trained leads](polars-horizon.md). With known covariates, call
`make_future_dataframe` and `get_missing_future` to check the plan for
the requested IDs and leads, then pass that plan to `predict`.

An `update` advances [selected histories](polars-partial.md). Linked
lag groups must advance together. The calibration errors stay fixed
even after delayed labels arrive. Run `calibrate_polars` on the extended
history to refresh both the errors and the fitted model. Archives include
historical observations and residuals. Keep them private and
use the [supported numeric estimators](polars-run.md).

## Refresh intervals without refitting

Call `recalibrate` with new observations to replace the stored errors
while keeping the trained estimators. The returned predictor advances
to the end of the new data. You can compare its intervals with the
original predictor, which stays at its previous cutoff.

```python
fresh = model.recalibrate(sales(100, 136), windows=12)
assert model.origins["origin"].to_list() == [100]
assert fresh.origins["origin"].to_list() == [136]
assert fresh.errors["origin"].min() == 109
print(fresh.predict())
```

Include every ID from its current origin through the same final timestamp.
Supply release times and covariates as you would for `update`. Falak issues
a forecast for each window before adding those observations to history.
A covariate must be known by the time its forecast is made. Only outcomes
released before the new cutoff count toward the intervals.

The saved number of windows and spacing apply by default. Set `windows`
and `step` to change them. Each window spans the maximum trained lead,
so `step` must be at least that long. The last window ends at the final
observation. Earlier rows and gaps between windows update the history
without adding calibration errors. Here, the last nine of twelve windows
count because the original `calibration_window` still applies.

## Calibrate on new series

Reuse fitted estimators for a new store or product with its own history.
`transfer` issues forecasts over the tail of that history and computes
fresh errors for each new ID, estimator and lead. It keeps the source
model intact and never mixes in errors from the original series.

```python
history = sales(60, 136).with_columns(unique_id=pl.lit("new"))
local = model.transfer(history)
assert local.asymmetric
assert local.errors.height == 18
predictions = local.predict(level=0.8)
assert predictions["lower"].null_count() == 0
print(predictions.select("unique_id", "ds", "lower", "upper", "n_calibration"))
```

Use previously unseen IDs and include all historical covariates and their
release times. The first calibration origin must fall on or after the
source cutoff. In this example, 12 disjoint windows of three steps start
at 100. Set `windows` and `step` on `transfer` to change that schedule.
At least two windows are required.

Transfers default to signed errors (`y - prediction`). Both limits can
move above or below the forecast when a model systematically underpredicts
or overpredicts. Pass `asymmetric=False` to center them on the forecast.
For signed intervals on the original panel, pass `asymmetric=True` and
a `level` to `calibrate_polars`, `polars_run` or `polars_cv`.

For `n` released signed errors, take the `k`th smallest and `k`th largest
errors and add them to the prediction, where
`k = floor((n + 1) * (1 - level) / 2)`. If `k` is zero, both limits
are null. The 80% interval above requires nine scores per ID, estimator
and lead. For 90% intervals, allow at least 19 windows and retain at
least 19 scores with `calibration_window`.
