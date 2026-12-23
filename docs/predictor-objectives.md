# Choose the error used to rank and blend

Use `metric="rmse"` to give larger misses more influence, or
`metric="wape"` to divide total absolute error by total absolute demand.
You can also [pass your own function](#rank-models-by-your-own-cost).
The same objective determines each ensemble vote, the leaderboard order
and the scores on subsequent data. This example prioritizes direction,
then breaks ties using root mean squared error. The first two days each
count twice as much as each later day.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

days = np.arange(120)
orders = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=len(days)),
    "y": 30 + days / 8 + 9 * np.sin(2 * np.pi * days / 7),
})
train, test = orders.iloc[:-7], orders.iloc[-7:]
priority = forecast.Predictor(
    7,
    metric="rmse",
    direction=True,
    horizon_weight=[2, 2, 1, 1, 1, 1, 1],
).fit(train, preset="fast", windows=4)
board = priority.leaderboard()
assert board.miss_rate.is_monotonic_increasing
print(board[["model", "miss_rate", "rmse"]])
print(priority.evaluate(test))
```

The leaderboard scores the ensemble on the same windows that chose its votes,
so its loss there is too good. For an honest number, learn and report on
separate dates with [`windows=(3, 2)`](predictor-stages.md), or compare every
model on later data with
[`forecast.predictor_leaderboard(priority, test)`](predictor-replay.md).
`ensemble_size` limits the votes and defaults to 10. On 24 blends for four
data sets, 100 votes had the same later error within the noise. With
`metric="mase"`, 25 votes take about twice as long to count as 10.

With `metric="mae"` or `"rmse"`, `direction_penalty` is measured in
target units. For WAPE a penalty of `0.05` adds five percentage points
if every direction is wrong. With `metric="smape"`, the same increase
uses `5` because sMAPE is reported on a 0–200 scale. WAPE requires a
nonzero target on at least one positive-weight row in each scored block.
If every target is zero, choose another metric. The WAPE report column
will be empty for those rows.

For a penalty in relative units, train on the same rows and inspect both
the error and the direction term.

```python
relative = forecast.Predictor(
    7, metric="wape", direction_penalty=0.05
).fit(train, preset="fast", windows=4)
board = relative.leaderboard()
np.testing.assert_allclose(board.loss, board.wape + 0.05 * board.miss_rate)
assert board.loss.is_monotonic_increasing
print(board[["model", "wape", "miss_rate", "loss"]])
```

The denominator is shared by every model tested on the same rows, so
WAPE and MAE give the same order when used alone. The relative scale
affects how much a wrong direction costs. To include worst-step error and
other criteria, use the default [joint ranking](ranking.md).

## Rank models by your own cost

A bakery loses $4 on every loaf it runs short and $1 on every loaf it
throws away. Pass that cost as `metric`. The function receives the rows of
one model, with `unique_id`, `ds`, `origin`, `horizon`, `reference`,
`actual` and `prediction`, and returns one number per row.

```python
def cost(rows):
    short = rows.actual - rows.prediction
    return np.where(short > 0, 4 * short, -short)


bakery = forecast.Predictor(7, metric=cost).fit(
    train, preset="fast", windows=4
)
board = bakery.leaderboard()
rows = bakery.validation_predictions()
best = rows[rows.model == board.model[0]]
np.testing.assert_allclose(board.loss[0], cost(best).mean())
print(board[["model", "mae", "loss"]])
```

The blend votes, the leaderboard and later scores all use the mean of your
function, reported as `loss`. Lead weights and direction penalties apply on
top. Your function sees every step of a window, also steps with a lead
weight of zero, so it can add up errors over the days. Those steps are left
out of the mean afterwards. The cost may be undefined there, for example
after dividing by a target of zero, but the function must not raise an
error. Saving such a predictor also saves your function, so
[load it](persistence.md#save-any-model) with `trusted=True`.

### Treat small moves as unchanged

`direction=True` counts any difference from the last observed value as a
move, even a very small one. If a change of less than 2% does not matter to
you, count it as unchanged in your own function.

```python
def wrong_direction(rows, band=0.02):
    moves = rows[["actual", "prediction"]].sub(rows.reference, axis=0)
    large = moves.abs().gt(band * rows.reference.abs(), axis=0)
    side = np.sign(moves.where(large, 0))
    return side.actual != side.prediction


steady = forecast.Predictor(7, metric=wrong_direction).fit(
    train, preset="fast", windows=4
)
print(steady.leaderboard()[["model", "mae", "loss"]])
```

`loss` is the share of forecasts with the wrong direction out of up, down
and unchanged. Set `band=0` to count every move.

## Compare series of different sizes

One large store can decide a ranking by MAE. These metrics put every series
on a common scale or measure a different cost.

| `metric` | Mean of | Use it when |
| --- | --- | --- |
| `"mase"` | Absolute error divided by the series' usual seasonal change | Series differ in size or have zeros |
| `"rmsse"` | The same ratio with squared errors, then a square root | Large misses matter more |
| `"mape"` | Absolute error as a percentage of the target | No target is zero |
| `"rmsle"` | Squared difference of `log(1 + y)`, then a square root | Targets are nonnegative and grow by factors |
| `"wcd"` | Absolute difference between running totals in each window, counting steps of weight zero | Stock carries over from day to day |

```python
stores = pd.concat([
    orders.assign(unique_id="small"),
    orders.assign(unique_id="large", y=orders.y * 40),
])
scaled = forecast.Predictor(7, metric="mase").fit(
    stores, preset="fast", windows=3
)
print(scaled.leaderboard()[["model", "mae", "mase"]])
```

For `mase` and `rmsse`, the seasonal change is the average difference
between values one season apart in the data passed to `fit`. It stays fixed
afterwards, so scores on later data are comparable. A daily series uses
seven days. Set another season with `metric_period`. Integer steps such as
`freq=1` have no calendar, so their season is one step unless you set it.
A series that never changes has no scale and does not count.

New series are measured on their own rows: those passed to `transfer` or
`adapt_predictor`, and those before the first window in `evaluate_panel`.
