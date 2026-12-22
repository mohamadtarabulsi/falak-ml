# Predict whether a series will rise, fall or stay flat

Use `direction_model()` when the sign of a move matters to a decision. For
example, a store may schedule extra packing staff if orders are likely to
rise above the last reported count. Compare the classifier with repeating
last week before choosing a staffing rule.

```python
import pandas as pd

from falak_ml.forecast import direction_model, run, seasonal

orders = pd.DataFrame(
    {
        "ds": pd.date_range("2025-01-01", periods=84),
        "y": [80, 90, 83, 92, 106, 73, 61] * 12,
    }
)
models = {"last_week": seasonal(7), "classifier": direction_model()}
result = run(
    orders,
    models,
    horizon=2,
    windows=8,
    direction=True,
    ensemble=False,
    select=False,
)
print(result.leaderboard[["model", "miss_rate", "direction_accuracy", "mae"]])
future = result.future.copy()
future["change"] = future["prediction"] - future["reference"]
print(future[["model", "ds", "reference", "prediction", "change"]])
```

Replace `orders` with a CSV path or DataFrame. Add `unique_id` for multiple
series, and `available_at` for delayed reports. The classifier returns a point
forecast in the original units. Turning on `direction=True` ranks **every**
model by its fraction of wrong directions, with mean absolute error breaking
ties. A predicted zero change counts as a miss if the actual value moves.
Inspect both metrics when the size of a miss matters too.

## How the classifier learns

At each forecast origin the model fits one classifier per lead, pooling
training rows across series. For lead two it labels each historical row
according to whether the level two periods later was higher, lower or equal.
Both levels must have been published before the current forecast origin.
Falak also checks what each training example could have used at the time.
It skips rows where the target history or target-date covariates arrived
at or after that historical origin. It repeats the current reporting delay
at each historical origin. Every lead needs at least one eligible example.
When calling the model directly, obtain its inputs with
`panel.window(origin, horizon, include_releases=True)`.

Every prediction uses the **same last published level** as its reference, including
when the first requested date is several steps beyond that level.

For each series and lead, the model adds the median historical change in
the predicted direction to the reference. If past increases were 2, 3 and
10 units and the classifier predicts an increase from 80, it returns 83.
A flat call or a direction never observed for that series and lead returns
80. When all pooled training labels agree, the model uses that single class
without fitting a classifier.

## Change the estimator or features

The default is a 32-tree `ExtraTreesClassifier` with a fixed seed. Supply
a cloneable scikit-learn classifier to change it.

```python
from sklearn.linear_model import LogisticRegression

model = direction_model(
    LogisticRegression(max_iter=1000),
    lags=(1, 2, 8),
    windows=(7, 14),
    calendar=False,
)
```

Lag one is the last observation and lag eight is seven periods earlier.
Each window contributes a trailing mean and population standard deviation.
The default uses lags 1, 2 and 7, a seven-period window and calendar features
for the forecast date. Pass `known` to `run` to include numeric covariates
for that date, with `known_at` strictly before the origin.

At the earliest backtest, allow at least the largest lag or window plus
the number of steps from the last published observation to the final
forecast date. With a 14-period window, a two-period horizon and one
unpublished period in between, this requires at least 17 published rows
per series.
