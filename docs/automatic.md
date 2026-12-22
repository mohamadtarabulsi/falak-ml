# Choose and test a forecast automatically

Use `auto_forecast` when you want a single forecast from a set of candidates.
It learns weights from an earlier part of the timeline, tests the combination
on later dates and predicts the next block. All presets run locally.

```python
from falak_ml import forecast

result = forecast.auto_forecast(
    "examples/daily.csv", horizon=1, windows=15, holdout=7, direction=True
)
print(result.weights)
print(result.validation)
print(result.holdout)
print(result.future[["unique_id", "ds", "prediction"]])
```

In this example, 15 forecast origins are reserved for selection, followed by
seven origins for evaluation. An origin can include many series. A forecast
counts as a miss if its change from the last released observation has a
different sign than the actual change. Flat counts as a third direction.

## Weigh forecast values and direction together

Choose a loss before looking at the holdout. If a wrong direction costs
as much as 15 units of additional absolute error, use this rule.

```python
from falak_ml import forecast

selection = forecast.auto_forecast(
    "examples/daily.csv", horizon=1, windows=15, holdout=7,
    metric="mae", direction_penalty=15,
)
columns = ["model", "mae", "miss_rate", "direction_accuracy", "loss"]
print(selection.validation[columns])
print(selection.holdout[columns])
```

The loss is `MAE + 15 × miss_rate`. A model with MAE 2 and a 40% miss
rate scores 8. A model with MAE 4 and a 20% miss rate scores 7 and wins.
Use the same settings in `run`, `backtest` and `tune`, or pass
`--metric mae --direction-penalty 15` to `forecast-panel`.

For series on different scales, choose `metric="smape"`. The value error
per forecast is `200 × |forecast − actual| / (|forecast| + |actual|)`,
with two zeros scoring zero. The penalty now uses percentage points.
A small absolute deviation near zero can produce a large percentage error.
Use MAE when the cost of a mistake depends on its size in original units.

Without a penalty, the value metric alone determines the ranking.
`direction=True` prioritizes the fewest wrong directions, using the value
metric to break ties. Each rule uses the last observed value released
before the forecast origin as the reference for every lead.

## Choose a budget

| Setting | Candidates |
| --- | --- |
| `preset="fast"` | Last value, seasonal, recursive and direct ridge |
| `preset="balanced"` | Fast plus random forest, two boosting methods, Theta and nonparametric sampling |
| `preset="comprehensive"` | Balanced plus automatic ARIMA and exponential smoothing, DLinear, GRU and PatchTST. Requires PyTorch |

Set `season` to the number of observations per cycle. With `direction=True` or a
`direction_penalty`, the presets also fit a classifier. Supply `models` for a custom set, including
your own forecasters. For example, pick a single winner using absolute error.

```python
selected = forecast.auto_forecast(
    "examples/daily.csv",
    models={
        "yesterday": forecast.model("naive"),
        "weekly": forecast.model("seasonal", period=7),
        "direct": forecast.model("ridge", strategy="direct"),
    },
    horizon=2,
    windows=10,
    holdout=5,
    ensemble_size=1,
)
print(selected.weights)
```

To cap search time or stop after a run of ties or worse scores, set
`time_limit` or `patience`. See [search budgets](tuning.md#limit-search-time).

## How selection works

1. Backtest candidates on the same origins. Drop labels published at or
   after `result.cutoff`, the first held-out origin. This also handles
   overlapping windows when `step < horizon`.
2. Add one candidate at a time to minimize the chosen loss. Each eligible
   forecast has equal weight. The same candidate can
   enter repeatedly. Keep the best combination seen in up to
   `ensemble_size` rounds. Ties favor the first candidate.
3. Freeze the weights. Refit selected candidates at each later origin using
   only released history. Intervals use earlier released errors from this
   evaluation period, so they may be missing at first.
4. Refit the active models for the next forecast. To reuse the same blend
   on more data, pass `{"blend": result.model}` to `forecast.predict` with
   the same horizon, frequency, covariates and history limits.

Report `result.holdout` as the evaluation score. Choosing a different preset
after looking at those scores makes that period part of model selection.
Reserve fresh dates for a new evaluation in that case.

## Command line

```sh
falak-ml forecast-panel examples/daily.csv \
  --horizon 1 --windows 15 --holdout 7 --direction \
  --preset fast --report --output selected-run
```

`validation.csv` compares candidates and their blend on the selection
period. `leaderboard.csv`, `backtest.csv` and `report.html` cover the
holdout. `manifest.json` records the weights and cutoff, and `future.csv`
has the next forecast. Use `--ensemble-size 1` for a single winner. Replace
`--preset fast` with repeated `--model` options to pick your own candidates.

## Candidate failures

`on_error="raise"` is the default. With `on_error="skip"`, a candidate that
raises an error or returns an unusable forecast table during validation
leaves the blend entirely. Inspect `result.failures` for the model, stage,
exception type and message. A failed candidate uses elapsed time and leaves
patience unchanged. Errors in shared inputs, an empty set of successful
candidates and failures on holdout or future origins still raise.
