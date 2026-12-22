# Evaluate published labels and choose actions

A production planner can prepare the north line, prepare the south line or
pay for an inspection. Preparing the wrong line costs more when the south
line is needed. Use this asymmetry to decide what to do with each forecast.

## Choose an action before labels arrive

Start with a prior-frequency classifier so each probability is easy to
interpret. Replace it with any [supported classifier](classification.md).

```python
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from falak_ml import forecast

data = pd.DataFrame({
    "unique_id": "line",
    "ds": pd.date_range("2025-01-01", periods=70),
    "y": np.resize(["north", "north", "south"], 70),
})
run = forecast.run_classification(
    data,
    models={"prior": DummyClassifier(strategy="prior")},
    classes=("north", "south", "idle"),
    horizon=2,
    windows=4,
)
costs = pd.DataFrame(
    {"north": [3, 0, 6], "south": [3, 1, 0], "inspect": 0.7},
    index=["idle", "north", "south"],
)
live = forecast.class_decisions(run.future, costs)
print(live[["ds", "prediction", "action", "expected_cost"]])
```

Each **row names the actual class**. Each **column names an action**.
The table gives a nonnegative loss in the same units for every pair.
Rows match the names in the probability columns, so their order can differ.

For each action, multiply its losses by the respective class probabilities
and sum. Choose the smallest expected cost. Ties favor the first action
column. For example, with probabilities of 80% north, 20% south and 0% idle,
the expected costs are 1.20 for north, 0.80 for south and 0.70 for inspection.
The model predicts north and the planner chooses inspection.

## Compare forecasts and policies at an evaluation date

```python
report = forecast.evaluate_classification(
    run.backtest,
    as_of="2025-03-12",
    by=("horizon",),
    bins=5,
    costs=costs,
)
print(report.scores)
first = report.confusion.query("horizon == 1")
print(first.pivot(index="actual", columns="prediction", values="n"))
print(report.classes)
print(report.reliability.query("label == 'north'"))
print(report.decisions[["ds", "action", "expected_cost", "realized_cost"]])
```

By default each model gets a separate report. Add any combination of
`unique_id`, `origin` and `horizon` to `by`. Each forecast counts once,
even when multiple origins predict the same date. Compare models on
matching targets and leads. Check `n` in each group for incomplete coverage.

- `scores` reports accuracy, balanced accuracy, macro F1 and the
  [log loss and Brier score](classification.md#read-the-scores).
  Smaller log loss and Brier scores indicate better probability forecasts.
- `confusion` counts actual labels by predicted label, including zeroes.
  `classes` breaks down support, precision, recall, F1 and one-versus-rest
  Brier scores. Undefined rates are missing. Labels use the text from
  `prob_<label>`, including for integer classes.
- `reliability` compares mean probability with observed rate in each
  occupied equal-width bin per class. The lower bound is inclusive and
  the last bin includes 1. Each class's expected calibration error (`ece`)
  averages absolute gaps weighted by bin counts. `macro_ece` averages
  these errors equally across all declared classes. Compare identical
  bin settings and inspect counts before interpreting a gap.
- With `costs`, the report adds mean expected and realized costs to
  `scores`. A smaller mean realized cost means the chosen actions cost
  less on those outcomes. Check individual losses in `decisions`. Without
  costs this field is `None`. Accuracy and confusion always evaluate the
  original predictions.

## Score saved forecasts when outcomes arrive

Keep the original probability columns. Supply the outcomes separately,
one row per series and target date. Use the same series ID type and
timezone-naive UTC timestamps throughout.

```python
labels = pd.DataFrame({
    "unique_id": "line",
    "ds": run.future["ds"],
    "y": ["north", "south"],
    "available_at": run.future["ds"] + pd.Timedelta(hours=8),
})
verified = forecast.evaluate_classification(
    run.future,
    labels=labels,
    as_of="2025-03-13 08:00",
    costs=costs,
)
assert verified.scores["n"].item() == 1
```

Only outcomes published **strictly before** `as_of` count. The second
outcome arrives exactly at the cutoff, so only the first is scored.
Unmatched forecasts are skipped and an empty evaluation raises an error.
Use either the separate label table or the backtest's `actual` and
`available_at` columns. All forecasts of one target must agree about its
label and publication time. Keep costs fixed before evaluating a holdout.
