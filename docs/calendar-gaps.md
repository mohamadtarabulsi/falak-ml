# Forecast through missing observations

A shop can miss a day's sales report without recording zero sales. Use
`inspect_gaps` to locate missing observations, then decide how long an old
value can stand in during training. The ordinary `run` function still
requires complete series on a shared calendar. To compare and save models
on such data, [set max_gap on a Predictor](#fill-gaps-while-comparing-models).

```python
import pandas as pd

from falak_ml.forecast import inspect_gaps, prepare_gaps, seasonal

sales = pd.DataFrame(
    {
        "unique_id": ["east"] * 6 + ["west"] * 4,
        "ds": [
            "2025-01-01", "2025-01-02", "2025-01-03",
            "2025-01-04", "2025-01-05", "2025-01-06",
            "2025-01-02", "2025-01-03", "2025-01-05", "2025-01-06",
        ],
        "y": [30, 28, None, 32, 31, 33, 15, 18, 22, None],
    }
)
print(inspect_gaps(sales, freq="D").to_string(index=False))

panel = prepare_gaps(sales, freq="D", max_gap=1)
print(panel.filled[["unique_id", "ds", "source_ds", "filled_y"]])
result = panel.run({"last": seasonal(1)}, horizon=1, windows=3, ensemble=False)
print(result.leaderboard[["model", "n", "mae"]])
print(result.future[["unique_id", "ds", "model", "prediction"]])
```

The report contains four missing observations.

| Series | Date | Reason | Treatment |
| --- | --- | --- | --- |
| east | Jan 3 | `blank` | Use the 28 sales from Jan 2 in training |
| west | Jan 1 | `late_start` | Start both series on Jan 2 |
| west | Jan 4 | `absent` | Use the 18 sales from Jan 3 in training |
| west | Jan 6 | `early_end` | Use the 22 sales from Jan 5 in training |

Each model gets four real outcomes across Jan 4–6. West has a single
observed outcome in those three windows. The next forecasts start on
Jan 7 for both stores. The same functions accept paths such as
`"daily_sales.csv"`.

## Fill gaps while comparing models

Pass `max_gap` to [Predictor](predictor.md) to accept the same kind of data
and keep one saved model. Series can start on different dates. One that
stops up to `max_gap` periods early still gets a forecast from the shared
origin.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = np.arange(60)
sales = pd.DataFrame(
    {
        "unique_id": np.repeat(["east", "west"], 60),
        "ds": np.tile(pd.date_range("2025-01-01", periods=60), 2),
        "y": np.concatenate([30 + days % 7, 80 + 2 * (days % 7)]),
    }
).drop(index=[20, 57, 118, 119])

predictor = forecast.Predictor(horizon=7, max_gap=2).fit(sales)
print(predictor.filled[["unique_id", "ds", "y"]].to_string(index=False))
print(predictor.predict().head())
```

Each missing target repeats an earlier value. That is the one from the season
before, such as the same weekday of last week, if it was the better guess in the
series so far. Otherwise, or if that value is missing too, it is the last
observed one. A direction score therefore still compares an outcome with a real
observation. The four replacements here train the models and never count in
validation, blending or calibration. With a `sample_weight` column they get
zero weight. [Networks](neural.md) train on them in the same way. `update`
applies the same limit across the boundary with the stored history. Known
inputs need a row for every date, with `y` left blank. `fit_quantiles`
follows the same rules, and every model there sees the repeated value.

In `fit` a [pretrained model](checkpoints.md) can see another value. Where a
series changes less over one season than over the steps since its last
observed value, the model reads the value from one season earlier. A season
is a day in hourly data, a week in daily data and a year in monthly data. On
24 hourly M4 series with 15% of the values removed, this lowered the error of
TiRex 2 by 26% to 32%. It also beat leaving the gap empty for Chronos and
Toto. Daily M4 series kept their last value.

The options below apply to `prepare_gaps`, which can also repeat the value
from an earlier season.

## Choose a calendar and a fill policy

- Set `freq` to a shared pandas frequency such as `"h"`, `"D"`, `"W-SUN"` or
  `"MS"`. Timestamps use UTC. For unrelated calendars or different forecast
  start dates, use [independent runs](independent.md).
- The first retained date is the latest first observation across series, so
  one late starter shortens all of them. Earlier real observations can still
  supply a fill in the same series. `Predictor(max_gap=...)` keeps the rows
  before that date. Each series must have at least one observed target.
- History ends at the last observed target across all series. Later blank
  rows supply future features. To include days when every series missed a
  report, set `end="2025-01-07"` in both calls and choose a suitable gap limit.
  The end date must be on the calendar and include every real target.
- Set `max_gap` to the longest consecutive absence you accept. A longer gap
  reaching the retained calendar raises an error. The default `period=1`
  carries the last real value forward. Use `period=7` on daily data for the
  most recent observed value on the same weekday. If no earlier observation
  exists in that seasonal phase, preparation fails. A seasonal donor can be
  older than `max_gap`.
- Both functions limit the expanded grid to `max_cells=2_000_000` ID and
  date pairs, including supplied future dates. Check the frequency and date
  range before increasing this limit.

## Publication times and evaluation

If you supply `available_at`, every observed target needs a publication time.
By default, targets become available one nanosecond before the next period.
An absent report is assumed detectable at period end. If you learned of the
absence later, include the row with blank `y` and record that time in
`available_at`. Each fill becomes available at the latest of the donor's
publication, the missing period's end and the recorded detection time.
A forecast origin can use only values released strictly before it.

Pass `known=["promotion"]` to include scheduled promotions. Supply numeric
values and a `known_at` timestamp on every retained row, including days with
blank targets and every requested future date. Feature values are never
filled. Unpublished covariates raise an error.

Use `panel.run(...)` to compare and predict, `panel.backtest(...)` for
historical scores alone or `panel.predict(...)` for point forecasts alone.
The training history can include fills, so the last training value used as a
directional reference can also be a fill. The outer evaluation excludes
filled targets from model selection, interval calibration and scores. If
every test cell is missing, comparison raises an error. Use longer evaluation
windows or call `panel.predict` when you only need forecasts.

For an audit, `panel.frame` contains the retained real targets and
`panel.filled` records each replacement, its reason, donor date, donor
publication time, value and effective release. Inspect the exact training
and prediction tables for an origin with `panel.window(panel.next_date, 1)`.
Keep the training table separate from your evaluation labels.
