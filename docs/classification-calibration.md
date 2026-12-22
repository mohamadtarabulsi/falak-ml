# Calibrate probabilities as outcomes arrive

A model that predicts dry weather with 90% confidence may be right only
three days in four. Temperature scaling can soften those forecasts before
you use them to decide whether to cover a crop. Use a walk-forward replay
to check whether the adjustment improves forecasts on your own data.

## Compare reliability before and after

Here are eight archived daily forecasts. Each outcome arrived one hour
after its forecast. The first four days supply the minimum sample for this
small example.

```python
import pandas as pd
from falak_ml import forecast

days = pd.date_range("2026-01-01", periods=8)
history = pd.DataFrame(
    {
        "model": "tree",
        "unique_id": "farm",
        "origin": days,
        "ds": days,
        "horizon": 1,
        "prob_dry": 0.9,
        "prob_wet": 0.1,
        "prediction": "dry",
        "actual": ["dry", "dry", "dry", "wet"] * 2,
        "available_at": days + pd.Timedelta(hours=1),
    }
)

replay = forecast.replay_classification(
    history, as_of="2026-01-09", window=4, min_rows=4
)
for report in (replay.before, replay.after):
    print(report.scores[["accuracy", "log_loss", "brier", "macro_ece"]])
print(replay.after.reliability)
```

| Forecast | Accuracy | Log loss | Brier | Macro ECE |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.75 | 0.6547 | 0.4200 | 0.150 |
| Calibrated | 0.75 | 0.6085 | 0.3975 | 0.075 |

The first four forecasts keep their original probabilities. On the next
four days, a temperature of two reduces the odds of dry weather from 9 to 1
to 3 to 1. The predicted class stays the same. Both evaluations include
all eight days, so the scores account for the initial wait for labels.
See [classification evaluation](classification-evaluation.md) for the
metric definitions, reliability bins and cost tables.

## Apply to the next forecast

With [run_classification](classification.md), pass `run.backtest` and
`run.future` as the two inputs. For the weather example, suppose the
next forecast also assigns 90% probability to dry weather.

```python
tomorrow = pd.Timestamp("2026-01-09")
future = (
    history.tail(1)
    .drop(columns=["actual", "available_at"])
    .assign(origin=tomorrow, ds=tomorrow)
)
adjusted = forecast.calibrate_classification(
    history, future, window=4, min_rows=4
)
print(adjusted[["temperature", "n_calibration", "calibration_end"]])
costs = pd.DataFrame({"wait": [0, 4], "cover": [1, 0]}, index=["dry", "wet"])
assert forecast.class_decisions(future, costs).action.item() == "wait"
assert forecast.class_decisions(adjusted, costs).action.item() == "cover"
```

Waiting costs four units on a wet day. Covering costs one on a dry day.
The estimated cost of waiting increases from 0.4 to 1.0 after calibration,
while covering now costs an estimated 0.75. You can supply `costs=costs`
to the replay to compare realized costs over time.

## Control the fit

- Use out-of-sample probabilities from the model version you intend to
  deploy. Give each version its own model name. For separate outcomes,
  omit `actual` and `available_at` from the history and pass the unique
  `unique_id, ds, y, available_at` table as `labels=`.
- At each origin, a fit uses only outcomes with `available_at < origin`.
  The audit columns give the eligible count and latest release included.
  For replay, `as_of` additionally limits evaluation to outcomes released
  strictly before that timestamp. All timestamps are timezone-naive UTC.
- Fits are separate by model and horizon. Set `by=("unique_id", "horizon")`
  to fit each series separately, or `by=()` to pool horizons per model.
  Each eligible forecast contributes once. Pooling overlapping horizons
  can give a target several votes.
- By default all prior releases participate and the minimum is 20 rows.
  A rolling `window` keeps recent releases, including all forecasts tied at
  its oldest release time. This can produce more than `window` rows.
- The fit minimizes historical log loss over a single temperature between
  0.25 and 4 by default. It rescales probabilities in proportion to
  `p ** (1 / temperature)`, flooring probabilities at floating-point epsilon
  before taking logarithms. A unit temperature retains the distribution.
  Class rankings stay fixed. A single scale cannot correct a preference
  for one class over another. Choose the grouping and window on earlier
  data, then check log loss, Brier score and action costs on later dates.
