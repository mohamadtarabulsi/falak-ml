# Bring an existing lag design to Falak

The two helpers below translate feature choices into ordinary Python arguments.
They require no extra forecasting packages. Fit a fresh estimator after
conversion. If you already have a fitted estimator in another library, see
[the migration guide](migration.md).

## Choose columns by lead

Use [MLForecast's horizon feature conventions](https://nixtlaverse.nixtla.io/mlforecast/forecast.html)
when each target date has more than one forecast vintage. Here a price
schedule is common to both leads. The one-day weather forecast belongs only
to lead one.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2026-01-01", periods=82)
rng = np.random.default_rng(10)
known = ["price", "rain_1", "rain_2"]
data = pd.DataFrame({
    "unique_id": "store",
    "ds": dates,
    "y": rng.normal(size=82),
    "price": rng.uniform(1, 4, 82),
    "rain_1": rng.uniform(size=82),
    "rain_2": rng.uniform(size=82),
    "known_at": dates.shift(-3),
})
plan = forecast.horizon_feature_plan(
    known, horizon=2, horizon_feature_templates=["rain_{h}"]
)
assert plan == {1: ("price", "rain_1"), 2: ("price", "rain_2")}
model = forecast.regression(strategy="direct", lags=[1, 7])
fitted = forecast.fit_regression(
    data.iloc[:80], model, horizon=2, known=known, known_by_horizon=plan
)
print(fitted.predict(future=data.iloc[80:].drop(columns="y")))
```

Each template must match a column and contain exactly one `{h}` placeholder.
Use positive integers without zero padding. The rest of the text matches
literally. For irregular names, pass `horizon_features={1: ["rain_1"],
2: ["rain_2"]}` instead. Unlisted columns are common. This follows the
[MLForecast feature selection rule](https://github.com/Nixtla/mlforecast/blob/main/mlforecast/core.py).
Falak also checks publication times. Set `known_at` to a time when every
selected value was public, strictly before its forecast origin.

For a sparse selection, pass the same list of leads to the helper and
`fit_regression`. To skip the first two dates and forecast leads 3 and 4,
set `horizon=2, output_chunk_shift=2` on both. A column reserved for lead
1 remains excluded from both leads. A matched lead beyond the largest
configured lead raises an error.

## Translate signed offsets

[Darts regression lags](https://unit8co.github.io/darts/generated_api/darts.models.forecasting.sklearn_model.html)
use negative offsets for past observations. A positive count requests
consecutive history. For future inputs a tuple `(p, f)` covers the range
`-p` through `f - 1`, whereas a list selects individual offsets.

```python
options = forecast.lag_options(
    [-1, -7],
    past=["inventory"],
    future=["price"],
    lags_past_covariates={"default_lags": 3},
    lags_future_covariates=(1, 2),
)
assert options == {
    "lags": (7, 1),
    "past_lags": {"inventory": (-3, -2, -1)},
    "future_lags": {"price": (-1, 0, 1)},
}
drivers = data[["ds", "unique_id", "price"]].assign(
    price_known_at=dates.shift(-3), inventory=rng.uniform(size=82)
)
targets = data.iloc[:80][["unique_id", "ds", "y"]]
recipe = forecast.covariate_regression(drivers, **options)
print(forecast.predict(targets, {"sales": recipe}, horizon=2))
```

Under `forecast.predict`, zero references the first unknown target date.
The example reads prices on the last observed date and next two dates.
Provide separate publication clocks for drivers released at different
times. The example assumes same-day inventory and prices announced three
days ahead. See [covariate lags](covariate-lags.md) for the release rules.

The converter supports one target named `y`. With just target history, pass
`**forecast.lag_options(7)` to `forecast.regression`. For covariates, use
per-column overrides with `default_lags` or one shared setting per group.
