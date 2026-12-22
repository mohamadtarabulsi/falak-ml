# Combine target transformations in order

Use `forecast.transform(..., steps=...)` to stabilize levels, subtract last
week's observation and scale the changes separately for each series. Each
positive integer is a differencing lag in observation periods. Each estimator
is a template for a fresh single-column scikit-learn transformer.

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer, RobustScaler

from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=90)
day = np.arange(len(dates))
data = pd.concat(
    [
        pd.DataFrame(
            {
                "unique_id": name,
                "ds": dates,
                "y": factor * (20 + day + 3 * np.cos(day * 2 * np.pi / 7)),
            }
        )
        for name, factor in [("east", 1), ("west", 10)]
    ],
    ignore_index=True,
)
model = forecast.transform(
    forecast.regression(lags=(1, 7), strategy="direct"),
    steps=[
        FunctionTransformer(np.log1p, inverse_func=np.expm1),
        7,
        RobustScaler(),
    ],
)
fitted = forecast.fit_regression(
    data[data.ds < dates[-1]], model, horizon=(1, 7, 14), fitted=True
)
first = fitted.predict()
assert set(first.horizon) == {1, 7, 14}
assert np.isfinite(fitted.fitted_values().prediction).all()
fitted.update(data[data.ds == dates[-1]])
latest = fitted.predict()
assert latest.origin.min() > first.origin.min()
print(latest[["unique_id", "ds", "prediction"]])
```

Each training window fits its own sequence from released targets. The
example applies the log transform to levels, computes seven-period changes
in the log and fits a robust scaler on those changes. A prediction first
undoes scaling, restores each difference using observations or earlier
predictions in the path and finally inverts the log. The result is in the
original units without a correction for nonlinear bias. At least one
observation must remain after subtracting the sum of the differencing lags.
The underlying model also needs enough rows for its features and leads.
Sparse direct forecasts with differences train the intermediate leads
needed to reconstruct a complete path.

## Using fitted state

- `update` and `replace_history` keep the training transformations fixed and
  rebuild the relevant differencing and lag history. Apply any
  `after_predict` adjustment in original units.
- `transfer` fits new local transformations on the replacement series. An
  optional `global_transformer` runs before the local steps and keeps the
  original pooled parameters.
- `fitted_values()` describes training predictions, including transformations
  estimated on that training window. For evaluation, backtest the full
  recipe separately at successive cutoffs.

## Check your own transformer

A transformer without a correct inverse would return forecasts in the wrong
units. After each fit, Falak therefore transforms the training targets, undoes
it and compares. Up to 1% of the values may differ, because
`QuantileTransformer` cuts off the few values beyond its sample of a large
table. A common mistake is a missing `inverse_func`:

```python
half = forecast.transform(
    forecast.regression(), steps=[FunctionTransformer(np.log1p)]
)
try:
    forecast.fit_regression(data, half, horizon=7)
except ValueError as error:
    print(error)
```

```text
FunctionTransformer cannot invert its own output. inverse_transform must return the targets given to transform
```

The same check covers `global_transformer`, a [`PanelStep`](pipeline.md) on
the target and the transformers in [Polars models](polars-global.md). It only
sees the training range, so a transformer can still fail on a forecast far
outside of it.

## Supported steps

Use pointwise, invertible, cloneable estimators with `fit`, `transform`,
`inverse_transform` and `get_params`. Each must accept one value at a time,
preserve row order and return one finite real column. Use only
transformations whose inverse covers the model's possible output range. The log example requires targets above -1.
For quantiles, use increasing transformations and omit differences.
Differences are supported for points and complete sample paths.

`steps` replaces the built-in local options such as `differences`, `log1p`
and `scale`. For example, `steps=[1, 7]` is equivalent to
`differences=(1, 7)`. Integer-only sequences use the existing portable
archive format. A model with estimator steps is saved as [Python
objects](persistence.md#save-any-model), so load it with `trusted=True`.
Saving with `data_only=True` rejects these steps. Distributed training offers
[its own transforms](distributed-transforms.md).
