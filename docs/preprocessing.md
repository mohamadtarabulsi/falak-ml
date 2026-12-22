# Inspect training windows and reuse features

Build the lags, static encodings and per-series scalers once for each
training fold. The same prepared data can fit several scikit-learn models.
Each fit clones its estimator and keeps independent forecast state.

```python
import pandas as pd
from sklearn.linear_model import Ridge
from falak_ml import forecast

history = pd.DataFrame({
    "ds": pd.date_range("2024-01-01", periods=50),
    "y": [10 + day % 7 for day in range(50)],
})
prepared = forecast.preprocess_regression(history, horizon=7)
rows = prepared.to_frame()
print(rows[["ds", "origin", "actual", "target", "lag1"]].tail())

first = prepared.fit(fitted=True)
second = prepared.fit(Ridge(alpha=0.1))
print(first.fitted_values().tail())
print(second.predict())
```

`origin` is the first date outside the input window. Each row predicts
`ds` at the given one-based `horizon`. The table keeps training rows in
estimator order, with the same release checks as
[fit_regression](global.md). For example, if the last input's
`available_at` equals the origin, that window is excluded. Only columns in
`prepared.feature_names` are estimator inputs. `target` is the response
passed to the regressor and `actual` is the original observation.
Use a fresh preparation for every fold so the scalers and feature
vocabulary see only its training history.

## Inspect fitted predictions

Pass `fitted=True` to `prepared.fit` or `forecast.fit_regression` to keep
the predictions for the training rows. `fitted_values()` returns them in
original units, with any differencing, scaling and `log1p` undone. Direct
and stacked fits include each trained lead. Recursive fits train on
one-step targets.

```python
bands = first.fitted_values(levels=[0.9])
fields = ["ds", "origin", "horizon", "actual", "prediction", "lower", "upper"]
print(bands[fields].tail(3))
```

`ds` is the predicted date and `origin` the first date that the lags did
not see. With differencing, a prediction at horizon 3 starts from the last
value before its origin and adds the predicted changes of all three steps,
never the actual values in between. Pass
`horizon=2` for the leads up to 2 or `horizon=[2]` for lead 2 alone. Each
coverage in `levels` adds one row per prediction, with a normal band from the
sample standard deviation of the residuals of that series and lead.

### Training error is not forecast error

The model has already learned from every `actual` in this table, so the
errors are usually smaller than those of a forecast. Use them to find odd
series and dates. To judge or choose a model, use a backtest, where each
forecast sees only earlier days:

```python
import numpy as np

rng = np.random.default_rng(1)
noisy = history.assign(y=100 + rng.normal(0, 5, len(history)).cumsum())
wide = forecast.regression(lags=range(1, 15))
fitted = forecast.fit_regression(noisy, wide, fitted=True).fitted_values()
backtest = forecast.regression_backtest(
    noisy, {"wide": wide}, horizon=1, windows=20
).predictions
print((fitted.actual - fitted.prediction).abs().mean())
print((backtest.actual - backtest.prediction).abs().mean())
```

The mean absolute error is 2.2 in training and 7.0 in the backtest of the
last 20 days.

### Replay several steps

For a recursive model, pass `fitted=4` to replay up to four leads from
each eligible training origin. Each path feeds its own predictions back
into the lags and stops at the end of the training fold or at the first
target whose known features were unavailable at the original origin.
The estimator and scalers still use the whole training fold. Multi-step
replay requires a recursive model without past-only covariates.

Updating lag state leaves this snapshot unchanged. A subset exposes only
its selected IDs. Transferring a fit to new series clears the snapshot,
and portable archives omit it.

## Adjust a prediction

```python
def inspect_inputs(features):
    print(features[["lag1"]])
    return features

predictions = first.predict(
    before_predict=inspect_inputs,
    after_predict=lambda values: values.clip(lower=0),
)
```

Both tables have the index `unique_id`, `ds` and `horizon`.

| | `before_predict` | `after_predict` |
| --- | --- | --- |
| Receives | A DataFrame with `feature_names` as columns | A Series |
| Units | Those of the estimator, after scaling and transforms | Original units of `y` |
| Recursive | Once per step, for all series | Once per step. The result feeds the next step |
| Direct | Once per lead, for all series | Once per lead. Other leads stay as they are |
| Stacked | Once, for all series and leads | Once, for all series and leads |

Return the table with the same rows, order and columns and with finite
numbers. You can change it in place, because it is a copy, but still have to
return it. Anything else stops the forecast and says what came back, for
example `after_predict must preserve index. It returned None.` Callbacks only
affect the current prediction. Fitted values never include them.

The Polars callbacks get [one table per model and lead](polars-cv.md) with
the keys as columns.
