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

Pass `fitted=True` to `prepared.fit` or `forecast.fit_regression` to
retain predictions for the training rows. `fitted_values()` returns a
copy in original units. Direct and stacked fits include each trained
lead. Recursive fits train on one-step targets. Use these rows for
residual diagnostics and a separate [backtest](forecasting.md) to
measure out-of-sample errors.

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
