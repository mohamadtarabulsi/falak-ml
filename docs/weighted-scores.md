# Compare forecasts by business priorities

A store with a long backtest contributes more rows than one that opened
recently. Decide whether to score each forecast or give each store a fixed
share of the comparison. In both cases you can give near-term errors extra
weight and compare each candidate with a baseline on exactly the same dates.

## Compare stores on different calendars

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

data = pd.concat(
    [
        pd.DataFrame(
            {
                "unique_id": name,
                "ds": pd.date_range(start, periods=12),
                "y": rate * np.arange(12),
            }
        )
        for name, start, rate in (
            ("A", "2025-02-01", 1),
            ("B", "2025-03-01", 3),
        )
    ]
)
result = forecast.run_independent(
    data,
    {"last": forecast.seasonal(1), "pair": forecast.seasonal(2)},
    horizon=2,
    windows=2,
    ensemble=False,
    select=False,
    level=None,
)
report = forecast.weighted_scores(
    result.backtest,
    baseline="last",
    series_weight={"A": 1, "B": 2},
    horizon_weight=(3, 1),
    series_average=True,
    as_of="2025-03-12",
)
print(report[["model", "n", "mae", "relative_mae", "win_rate", "tie_rate"]])
```

- By default, each observation gets its series priority times its lead
  priority. With `series_average=True`, compute each metric separately for
  each series using lead weights, then average the resulting scores by series
  priority. Here B gets two thirds of the final score if both stores have
  published observations. Zero priorities exclude observations.
- `relative_mae` below one favors the candidate. It divides each model's MAE
  by the baseline MAE. `win_rate` counts strictly smaller absolute errors
  and `tie_rate` measures equal errors. Both are weighted fractions.
  Ratios with a zero denominator are undefined. An undefined series score
  propagates to the average so the comparison keeps the same set of stores.
- Add `by=("unique_id", "horizon")` to see which store or lead drives the
  result. You can also group by `origin`. Counts are raw observations with
  positive weight, even when averaging by series.
- Supply priorities for every series and lead before applying `as_of`.
  The report uses only labels released strictly before that UTC instant.
  Models must share the same original schedule and agree on actuals,
  release times and the last observed value (`reference`) at each origin.

## Decide when to reserve extra capacity

Suppose daily demand above 14 requires extra capacity. Missing an event
costs four times as much as a false alarm. Use historical samples to score
the policy, then make the same decision from future samples.

```python
import pandas as pd

from falak_ml import forecast

data = pd.DataFrame(
    {
        "ds": pd.date_range("2026-03-01", periods=10),
        "y": [4, 3, 8, 6, 9, 13, 11, 10, 13, 18],
    }
)
model = {"trend": forecast.kalman_samples(seed=23, num_samples=19)}
past = forecast.probabilistic(data, model, horizon=2, windows=2)
scores = forecast.exceedance_scores(past, 14, miss_cost=4, by=("horizon",))
print(scores[["horizon", "n", "brier", "recall", "mean_cost"]])

future = forecast.probabilistic(data, model, horizon=2)
alarms = forecast.exceedance_probabilities(future, 14, miss_cost=4)
print(alarms[["ds", "probability", "cutoff", "alarm"]])

losses = forecast.weighted_scores(past, levels=(0.8,))
print(losses[["model", "mae", "crps", "wis"]])
```

A sample counts only when it is strictly above the threshold. You can pass a
threshold per series, such as `{"A": 10, "B": 14}`. The default alarm cutoff is
`false_alarm_cost / (false_alarm_cost + miss_cost)`, so a probability of 0.2
or higher triggers an alarm here. An explicit `cutoff` overrides the decision
rule. Changing the cutoff can affect cost while leaving the probability
forecast unchanged. The score table reports binary Brier loss, raw confusion
counts and weighted rates and costs. Undefined rates are `NaN`. Use `as_of`
for a historical publication cutoff and fix the policy before evaluating it
on held-out data.

`weighted_scores` can compare point, sample and quantile forecasts as
separate positional arguments with distinct model names. It uses the
median for distribution point errors. Explicit quantile grids must match
and include 0.5. For sample-only distributions the default quantiles for
quantile loss are 0.1, 0.5 and 0.9. Sample forecasts also receive CRPS and a
three-class direction Brier score. Specify central coverages in `levels` to
add weighted interval score (WIS). Explicit quantile forecasts must include
both endpoints of every requested interval. Unsupported scores are `NaN`.
