# Train an estimator with named features

Use `iter_xy()` to inspect the exact rows used by each estimator. To keep
forecasting from the fitted history, wrap a scikit-learn regressor with
`frame_regressor()` and pass it back to the same prepared design. This lets a
column selector refer to lag names during training and prediction.

## Select lags by name

```python
import numpy as np
import pandas as pd
from sklearn import compose, linear_model, pipeline, preprocessing

from falak_ml import forecast

steps = np.arange(48)
history = pd.DataFrame({
    "unique_id": "store",
    "ds": pd.date_range("2025-01-01", periods=len(steps)),
    "y": 20 + 0.3 * steps + np.sin(steps),
    "volume": steps + 1.0,
})
prepared = forecast.preprocess_regression(
    history,
    forecast.regression(strategy="direct"),
    horizon=[1, 3],
    sample_weight="volume",
)
for lead, features, target, weights in prepared.iter_xy():
    assert len(features) == len(target) == len(weights)
    assert tuple(features.columns) == prepared.feature_names
    print(lead, len(target))

select = compose.ColumnTransformer([
    ("lags", preprocessing.StandardScaler(), ["lag1", "lag7"])
])
ridge = pipeline.make_pipeline(select, linear_model.Ridge())
fitted = prepared.fit(prepared.frame_regressor(ridge))
predictions = fitted.predict()
assert list(predictions["horizon"]) == [1, 3]
print(predictions)
```

The adapter is a scikit-learn pipeline. Its `frame` step restores the ordered
feature names. Its `estimator` step receives a pandas DataFrame for every fit
and prediction, including intermediate recursive steps. The target and weights
stay numerical arrays. Weights go to the final regressor and compatible
pipeline steps. A weighted fit rejects a final estimator that cannot take
`sample_weight`. Build the adapter on the same prepared object you fit.
Rebuild it if the feature set changes. Portable archives do not store this
custom pipeline.

## Use named Polars columns

With the Polars extra installed, continue with the same history. A single
preparation supports a mixture of estimators expecting frames or arrays.

```python
import polars as pl

panel = forecast.preprocess_polars(
    pl.from_pandas(history).lazy(),
    horizon=3,
    strategy="stacked",
    sample_weight="volume",
)
lead, features, target, weights = next(panel.iter_xy())
assert lead is None
assert isinstance(features, pl.DataFrame)
assert set(features["horizon"]) == {1, 2, 3}
models = {
    "named": panel.frame_regressor(linear_model.Ridge()),
    "array": linear_model.Ridge(),
}
rows = panel.fit(models).predict()
np.testing.assert_allclose(
    rows.filter(model="named")["prediction"],
    rows.filter(model="array")["prediction"],
)
```

Choose estimators that accept Polars input for the named adapter.
Prefix an estimator's fit options with `estimator__` inside its entry in
`fit_kwargs`, following scikit-learn's pipeline convention.

## Extract training matrices

Each call to `iter_xy()` yields `(lead, X, y, weights)` once per fitted
estimator in a single model. Direct training produces one batch per lead,
including intermediate leads required for inverse differencing. Recursive
training produces one batch at lead one. Stacking produces one batch with
`lead=None` and a numeric lead input called `lead` in pandas and `horizon`
in Polars. Weights are `None` unless requested.

The default returns a DataFrame and Series in the preparation's backend.
Use `iter_xy(as_numpy=True)` for independent, writable NumPy arrays. Only
the model inputs appear in `X`. For dates and identifiers use `to_frame()`.
Both interfaces report targets on the training scale. To validate on later
dates, prepare each training fold separately so scaling and feature selection
cannot see the evaluation period.
