# Compare forecasts on your own data

Follow the [GitHub installation steps](install.md#install-from-github) to get
the forecast command and the sample files. Run these examples from
the repository root. To try your data, replace `examples/daily.csv` with
the path to your file.

```sh
falak-ml forecast examples/daily.csv --lags 1 7 --horizon 1 --baseline lag_7
```

It prints one line of JSON. Laid out and rounded, it holds:

```text
"metric": "Mean absolute error", "predictions": 112, "confidence": 0.95,
"baseline": "lag_7", "baseline_score": 4.545,
"models": [
  {"model": "linear", "score": 4.290,
   "difference": -0.255, "lower": -0.654, "upper": 0.176},
  {"model": "forest", "score": 4.929,
   "difference": 0.385, "lower": -0.116, "upper": 0.867}
]
```

Each model predicts the same dates. The baseline copies the value from
seven days before the forecast. `score` is the average error of a model. A
negative `difference` means that it made smaller errors than the baseline.
`lower` and `upper` give a 95% interval for the difference. If it spans zero,
as it does for both models here, the test period leaves the winner uncertain.

## Prepare a CSV

Your file has other column names, dates such as 1/31/2025 or missing days?
[`forecast.clean_data`](cleaning.md) turns it into the table below, and
[`falak-ml auto`](auto.md) does that and forecasts in one command.

Use one row per day per series. For example, two stores might report sales
at different times.

```csv
unique_id,ds,y,available_at
east,2025-01-06,47,2025-01-06T22:00:00Z
west,2025-01-06,90,2025-01-06T23:45:00Z
```

- `ds` is a date in YYYY-MM-DD format. Each series needs consecutive days
  without duplicates. Check what a missing day means before filling it.
- `y` is the observed number. Use only observations you want to include in
  model comparison. Reserve a final period for testing the chosen model.
- Omit `unique_id` for a single series. Each series gets its own lag history.
  A shared model learns from all series. The identifier stays out of the
  feature matrix.
- `available_at` records when the number became known. Include a time zone.
  Omitting the column means the value was known by the end of that UTC day.

Forecasts start at midnight UTC. A Monday decision predicts Monday with
`--horizon 1` and Sunday with `--horizon 7`. At either horizon, `lag_1`
means Sunday's value from **before** the decision. If it arrives at or after
Monday midnight, choose older lags. Falak rejects inputs that arrive too late
and excludes unresolved outcomes from each training set.

The sample has 91 days per store. Seven days supply the initial lags,
28 days start the training window and 56 days remain for scoring. The
models refit weekly and receive fresh inputs each day. The interval needs
at least twice `--block-size` distinct test dates. The default block is
seven days.

If a toy series repeats every week exactly, `lag_7` can equal the target
on every row. The exact-copy check flags this. Inspect the dates and try
a different lag and baseline.

## Bring your own estimator

Pass a scikit-learn estimator or pipeline for each model. The example
adds an exponentially weighted average of past values. A weight of 0.3
gives yesterday 30% of the weight after initialization. The remaining 70%
comes from the previous average.

```python
import csv

from sklearn.linear_model import Ridge

from falak_ml import forecasting
from falak_ml import leaderboard

with open("examples/daily.csv", encoding="utf-8", newline="") as file:
    panel = forecasting.daily_series(csv.DictReader(file), ewm={1: 0.3})

results = leaderboard.evaluate(
    panel.data, models={"ridge": Ridge()}, baseline="lag_7"
)
for entry in results:
    print(entry.name, entry.evaluation.score, entry.gap.lower, entry.gap.upper)
```

Each fit uses a fresh clone of the estimator. Put any learned preprocessing
in the pipeline. For your own feature columns and individual publication
times, see the [validation guide](validation.md).

## Use the folds with scikit-learn

Continue with the same panel. Keep the rows in their original order so the
fold indices still point to the right observations.

```python
import datetime

from sklearn.model_selection import cross_val_score

from falak_ml.cv import walkforward

data = panel.data
splitter = walkforward.WalkForwardSplitter(
    train_window=datetime.timedelta(days=28),
    test_window=datetime.timedelta(days=7),
    step=datetime.timedelta(days=7),
    mode="expanding",
)
cv = splitter.as_sklearn(data.decision_times, label_ends=data.label_ends)
errors = -cross_val_score(
    Ridge(), data.x, data.y, cv=cv, scoring="neg_mean_absolute_error"
)
print(errors)
```

The same `cv` works with `GridSearchCV`. For retrospective analyses,
`CombinatorialPurgedSplitter.as_sklearn` can also include training rows
after a test window. Use walk-forward folds to simulate live forecasts.

## Compare errors across scales

For each series and fold, use evenly spaced history from the training
period only. MASE divides mean absolute error by the average absolute
seasonal change in that history. RMSSE uses root mean square errors.
Both require more than one season of history and reject a zero denominator.

```python
from falak_ml import scaled_errors

score = scaled_errors.mase([5, 7], [5, 6], history=[1, 2, 3, 4], season=1)
print(score)  # 0.5
```

See the [bike rental benchmark](daily-benchmark.md) for longer horizons
and the [Darts and MLForecast example](external-forecasts.md) for running
both libraries on the same dates. The [source credits](../THIRD_PARTY_NOTICES.md)
describe the moving average and scaled errors included in Falak.
