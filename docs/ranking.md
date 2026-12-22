# Choose a forecast by value and direction

A forecast of 99 for an actual of 101 misses by two. If the last published
value was 100, it also gets the direction wrong. A forecast of 104 misses
by three and gets the direction right. Set the cost of that tradeoff before
evaluating the final test period.

## Compare forecasts

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

t = np.arange(80.0)
data = pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=80),
                     "y": t / 20 + 3 * np.sin(t * 2 * np.pi / 7)})
models = {
    "last": forecast.model("naive"),
    "weekly": forecast.model("seasonal", period=7),
}
run = forecast.run(data, models, horizon=3, windows=10, level=None,
                   select=True, metric="balanced")
print(run.leaderboard[["model", "mae", "direction_accuracy", "score"]])
print(forecast.rank(run.backtest, by=("horizon",))[["model", "horizon", "score"]])
```

Use `metric="balanced"` in a run, tuning search or automatic forecast.
The CLI accepts `--metric balanced`. With `select=True` each selection
uses only earlier results whose actuals had been released at the forecast
origin. The retrospective leaderboard uses every evaluated window. Keep
a later test period separate to measure a policy you chose on this board.

## Read the score

A higher score is better. Each component is a loss between zero and one.
Subtract the weighted average from one and multiply by 100. A score of 90
means the weighted loss was 0.10. Read `direction_accuracy` for the share
of correct directions and `mae` for the typical absolute miss in target units.

| Component | Default share | What increases the loss |
| --- | ---: | --- |
| Value | 35% | Larger average symmetric error |
| Direction | 30% | More incorrect up, flat or down predictions |
| Bias | 10% | Persistent overprediction or underprediction for a series and lead |
| Large errors | 15% | Larger root mean square symmetric error |
| Worst horizon | 10% | High mean of value and direction losses at the weakest lead |

Symmetric error is the absolute miss divided by the sum of the absolute
actual and predicted values. Two zeros contribute zero. Its mean equals
sMAPE divided by 200. For bias, keep the sign of the error, average within
each series and lead, and average the absolute group means by row count.
Direction compares both values with the last published target at the origin.
A flat prediction on a move counts as a miss. On series near zero or with
many sign changes, check MAE too. Symmetric errors saturate when the
prediction and actual have opposite signs.

## Set the priorities

```python
weights = forecast.Ranking(value=6, direction=3, bias=1, large_errors=0,
                           worst_horizon=0)
board = forecast.rank(run.backtest, weights=weights)
print(board.filter(regex="^(model|score|error_|weight_)"))
```

Pass `metric=weights` to use these relative weights during selection.
The example puts 60% on typical value error, 30% on missed directions and
10% on bias. Weights are relative to one another and independent of the
other models. To charge a fixed cost per miss in target units instead,
use `metric="mae", direction_penalty=2.0`. That adds two units per wrong
direction before averaging across observations.

## Include prediction intervals

```python
intervals = forecast.run(data, models, horizon=3, windows=10, level=0.8)
bt = intervals.backtest
# Let every lead accumulate enough calibration errors before scoring bounds.
ready = bt["lower"].notna().groupby(bt["origin"]).transform("all")
ranked = forecast.rank(bt.loc[ready], level=0.8, interval_weight=0.2)
print(ranked[["model", "score", "interval_score", "weight_interval"]])
```

The first windows train the intervals. The example keeps only whole
origins with bounds for every model and lead. For a benchmark, set a
shared warm-up in advance and investigate any missing intervals after it.

The interval score charges the width plus the distance outside the interval
multiplied by `2 / (1 - level)`. A narrow interval helps only if it covers the
actual often enough. The bounded loss divides the mean interval score by
itself plus the mean of `max(abs(actual), abs(reference))`. Two zeros give
zero. In this example, the interval loss takes 20% and the five point losses
share the remaining 80%. Use intervals on completed backtests with matching
levels. Every candidate needs bounds on every scored row.

For any comparison, every model must cover the same series, origins and
leads, with identical target dates, release times, actuals and references.
Within each series, every lead issued at an origin uses one reference.
Overlapping forecasts for the same target date must share its outcome and
release time. If you include `train_end`, it must precede the origin.
To inspect subgroups, pass `by=("unique_id",)`, `by=("horizon",)` or both.
