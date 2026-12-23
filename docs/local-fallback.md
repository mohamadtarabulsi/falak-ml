# Keep independent forecasts running when one fit fails

A local estimator may encounter a singular matrix for one store. Wrap it in
`local_fallback` to forecast other stores normally and repeat a recent cycle
for the affected store. Choose thresholds before evaluating the model.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

sales = pd.DataFrame({
    "unique_id": np.repeat(["closed", "open"], 42),
    "ds": list(pd.date_range("2025-01-01", periods=42)) * 2,
    "y": np.r_[np.zeros(42), 12 + np.arange(42) % 7],
})
safe = forecast.local_fallback(
    forecast.model("drift"), period=7, min_history=14, constant=True
)
evaluation = forecast.run(
    sales, {"local": safe}, horizon=7, windows=3, ensemble=False, select=False
)
print(evaluation.future)

dates = pd.date_range("2025-02-12", periods=7)
future = pd.MultiIndex.from_product(
    [["closed", "open"], dates], names=["unique_id", "ds"]
).to_frame(index=False)
report = safe(sales, future, freq="D")
print(report[["unique_id", "fallback"]].drop_duplicates())
```

The closed store reports `constant`. The open store has no fallback reason.
A direct call returns a reason on every affected row. Standard evaluation
and saved Predictors retain their usual output columns and log warnings
with each affected ID, forecast origin, chosen lag and cause. A Predictor
can save the wrapper when its inner recipe is a supported local model.

The fallback repeats the last complete cycle or the last released value
if a cycle is unavailable. It starts at the first missing date, including
any gap between the last available target and the issue date. Recovery
handles `NoFitError`, which Falak's own models raise when they find no usable
fit, and `LinAlgError`, `FloatingPointError` and `OverflowError` from
the individual model call. Set `min_history` explicitly for estimators with
a minimum training length. Input errors, invalid output, missing
dependencies and other exceptions still stop the run.

Without the wrapper, one series that can't be fitted stops the run. The
message names it, and mentions `local_fallback` where the wrapper would help.
Continue with `sales` from above. State-space models need `statsmodels`.

```python
try:
    forecast.predict(
        sales, {"arima": forecast.model("state_space_arima")}, horizon=7
    )
except ValueError as error:
    print(error)
```

```text
Series 'closed': Constant target or collinear model inputs. For point forecasts, forecast.local_fallback(model) repeats recent values for such a series.
```

Use an independent point model for each series. Joint panel models, mixed
features and sampled outputs need different handling. Calling the wrapper
with a pooled learner would refit that learner separately for every ID.
