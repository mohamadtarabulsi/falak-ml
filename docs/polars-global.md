# Fit one target transformation across a Polars panel

Use `global_transformer` when a unit of change should mean the same thing
across series. A shared standard scaler centers and scales every series using
all released training observations. A longer series contributes more values
to the estimate. To standardize each series independently, use
[`scale="standard"`](polars-frozen.md) instead.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from sklearn.preprocessing import StandardScaler

from falak_ml.forecast import load_polars, preprocess_polars

data = pl.DataFrame({
    "unique_id": ["A"] * 30 + ["B"] * 30,
    "ds": list(range(30)) * 2,
    "y": list(range(30)) + list(range(110, 140)),
})
prepared = preprocess_polars(
    data.lazy(),
    freq=1,
    lags=(1, 7),
    horizon=(1, 3),
    global_transformer=StandardScaler(),
)
model = prepared.fit(fitted=True)
print(model.fitted_values().head())
forecast = model.predict()
print(forecast)

with TemporaryDirectory() as folder:
    path = Path(folder) / "sales.falak"
    model.save(path)
    restored = load_polars(path)
    assert restored.predict().equals(forecast)
```

Pass the same option to `fit_polars`, `polars_cv` or `polars_run`. Each
refit clones the transformer and uses only targets published strictly before
that origin. Predictions, skipped refits, updates and transfers keep the
training parameters. A subset keeps the full panel's parameters too.

`prepared.to_frame()` exposes training features and targets on the transformed
scale. Forecasts, fitted predictions and the `after_predict` callback use
original units. Recursive prediction transforms an edited forecast before
feeding it into the next step.

Supply a cloneable scikit-learn transformer with `fit`, `transform` and
`inverse_transform`. It must preserve one finite output per input observation
in a single column. Each fit checks that it [can undo its own
output](target-steps.md#check-your-own-transformer). Use this keyword for a standalone transform. To combine
steps, specify the entire sequence in `target_transforms`.

Model archives support `StandardScaler`, `RobustScaler` and `MinMaxScaler`
with clipping disabled and hold only their numerical parameters. A model with
any other transformer is saved as [Python
objects](persistence.md#save-any-model) and loads with `trusted=True`.

## Forecast changes on a shared scale

The order matters. For cumulative counts, first difference each series.
Then compress the changes with `log1p` and fit a shared scaler on the
result. Taking logs before differencing would model relative growth.

```python
changes = preprocess_polars(
    data.lazy(),
    freq=1,
    lags=(1, 7),
    horizon=(1, 3),
    target_transforms=[("difference", 1), "log1p", StandardScaler()],
)
counter = changes.fit(fitted=True)
predictions = counter.predict()
assert predictions["prediction"].to_list() == [30, 32, 140, 142]
with TemporaryDirectory() as folder:
    path = Path(folder) / "counters.falak"
    counter.save(path)
    assert load_polars(path).predict().equals(predictions)
```

Use a nonempty list or tuple. Repeat `("difference", lag)` for multiple
differences, or write the lag alone, as in `[1, "log1p", StandardScaler()]`.
You can include one local scale (`"standard"`, `"robust"`, `"minmax"` or
`"mean_abs"`), one power (`"log1p"` or `"boxcox"`) and one shared
transformer in any order. The inputs to each step must be valid there. For
example, after differencing, `log1p` requires every change to exceed −1, and
Box–Cox requires strictly positive changes. Leave the separate transform
options unset. With local scaling or Box–Cox, `freeze_scale=True` keeps the
training statistics on updates.

When a horizon skips intermediate dates, the model predicts the missing
steps needed to undo the differences and returns the requested leads.
Each difference uses its own history on the scale at that step. A recursive
`after_predict` edit in original units goes back through the entire chain
before it becomes a lag.
