# Simulate demand with exponential smoothing

If one day is busier than expected, tomorrow's level estimate may rise too.
Each sample from `ets_samples` carries its own updated state across the
forecast horizon. For a seven-day staffing decision, sum each sample's
seven predictions before taking quantiles. Adding seven daily quantiles
would assume that every day has the same rank within its distribution.

## Estimate a weekly total

Download the UCI Bike Sharing dataset as `/tmp/bike-validation.zip` using
the [daily benchmark instructions](daily-benchmark.md#reproduce-the-comparison).
The example uses a weekly seasonal cycle and assumes each daily count
becomes available one day later. Forecasts use only counts released
strictly before each issue time. Simulations advance through any reporting
gap before the first scored day.

```python
from zipfile import ZipFile

import pandas as pd

from falak_ml import forecast
from falak_ml.forecast import smoothing_distribution as smoothing

with ZipFile("/tmp/bike-validation.zip") as archive:
    with archive.open("day.csv") as source:
        days = pd.read_csv(source, parse_dates=["dteday"])

rentals = pd.DataFrame(
    {
        "ds": days.dteday,
        "y": days.cnt,
        "available_at": days.dteday + pd.Timedelta(1, "D"),
    }
)
model = smoothing.ets_samples("AAA", period=7, num_samples=2000, seed=7)
paths = forecast.probabilistic(rentals, {"weekly": model}, horizon=7)
keys = ["unique_id", "origin", "model"]
totals = paths.groupby(keys + ["sample"])["prediction"].sum()
print(totals.groupby(level=keys).quantile([0.1, 0.5, 0.9]))
```

Use `smoothing.auto_ets_samples(period=7)` to select an ETS structure
on each training history, or `smoothing.auto_ces_samples(period=7)` for
complex exponential smoothing. Each uses the same fitting and selection
criteria as the corresponding point model. `auto_ets_samples` compares ten
structures, or [all 30](statistical.md#how-many-ets-structures-to-compare) with
`forms="all"`. All three models use target history alone.

## Evaluate and calibrate daily bands

The next example uses the same simulations to construct daily 80% bands.
The first 26 weekly forecasts form a separate calibration set. Forecasts
for the following 26 weeks refit on newly released counts. The calibration
set stays fixed. Each correction uses only calibration errors for that
series and lead with labels released before the forecast's origin.

```python
model = smoothing.ets_samples(
    "AAA", period=7, num_samples=2000, seed=7, quantiles=(0.1, 0.5, 0.9)
)
rows = forecast.probabilistic(
    rentals, {"weekly": model}, horizon=7, windows=52, step=7
)
origins = sorted(rows.origin.unique())
bands = forecast.conformalized_quantiles(
    rows[rows.origin < origins[26]],
    rows[rows.origin >= origins[26]],
    level=0.8,
)
for prefix in ("raw_", ""):
    left, right = bands[prefix + "lower"], bands[prefix + "upper"]
    print(bands.actual.between(left, right).mean(), (right - left).mean())
```

On the 182 held-out days from July 3 through December 31, 2012, the
correction covered 18 additional days. Average width increased by 38%.

| Daily 80% band | Days inside | Coverage | Mean width in rentals |
| --- | ---: | ---: | ---: |
| Simulated | 131 of 182 | 72.0% | 2,214 |
| Conformalized | 149 of 182 | 81.9% | 3,058 |

These results measure marginal daily coverage on this particular split.
The correction leaves the paths unchanged. Check weekly totals separately
if that is the quantity driving the decision.

## How simulation works

- With `method="bootstrap"` the model resamples one-step innovations after
  initialization. Additive errors are centered. Multiplicative factors are
  rescaled to unit mean to retain positive support.
- With `method="parametric"` additive shocks are Gaussian. Multiplicative
  shocks use a unit-mean lognormal factor. Both laws match the fitted
  innovation second moment in their respective units.
- Each draw updates the same recurrence used to fit the model. The
  [tests](../tests/test_forecast_smoothing_distribution.py) compare
  additive and multiplicative damped trends with
  [statsmodels simulation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.exponential_smoothing.ets.ETSResults.simulate.html)
  under identical initial states, gains and shocks.
- A multiplicative model has no state at zero. A path that would fall that
  far stops at one percent of the lowest observation and carries on from there.
- Paths condition on fitted parameters and model choice. Shocks are
  independent across series and time. The state updates create dependence
  across leads within a series. A fixed seed reproduces the draws for an
  unchanged panel.
- At least two innovations must remain after initialization. Multiplicative
  terms require positive data and states. A draw outside this domain raises
  an error. Additive models can produce fractional or negative values.
