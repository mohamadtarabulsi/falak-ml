# Diagnose errors by forecast lead

A model that repeats yesterday's demand may miss a weekly pattern. Inspect
out-of-sample errors separately for each model, series and forecast horizon to
see which patterns are left. Run `python -m pip install "falak-ml[forecast]"`
for the tables and `falak-ml[diagnostics]` to plot them.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

data = pd.DataFrame(
    {
        "unique_id": "west",
        "ds": pd.date_range("2025-01-01", periods=90),
        "y": 100 + 5 * np.cos(2 * np.pi * np.arange(90) / 7),
    }
)
run = forecast.run(
    data,
    {"last": forecast.seasonal(1)},
    windows=50,
    horizon=2,
    step=1,
    select=False,
    ensemble=False,
)
checks = forecast.residual_diagnostics(run, as_of="2025-04-01", max_lag=7)
print(checks.summary[["horizon", "n", "mean_residual", "ljung_box_p"]])
weekly = checks.lags.query("lag == 7")
print(weekly[["horizon", "acf"]])
assert len(weekly) == 2 and (weekly.acf > 0.7).all()
figure = checks.plot(horizon=1, bins=10)
# figure.savefig("one-day-errors.png")
```

The lag-seven correlations suggest testing a weekly seasonal baseline on
new origins. The chart shows errors over time, the histogram with a fitted
normal curve and the autocorrelation function (ACF). Select exactly one
stream with `model`, `unique_id` and `horizon` if the report contains several.

## Which errors enter a report?

`rows` contains the signed [historical errors](residuals.md) from a run,
regression backtest or forecast table. Positive values mean the model
underpredicted. Distribution forecasts use their median. Only outcomes
released strictly before the UTC `as_of` timestamp enter the calculation.
Omit the cutoff to include all recorded outcomes.

Set `freq` to the spacing of target dates at a fixed horizon. For example,
use `freq="7D"` when daily forecasts start once a week. The default is daily.
`observed_fraction` covers the span between each stream's first and last
released targets. An internal missing observation produces `status="gaps"`.
Duplicate or off-grid targets raise an error. No gaps are interpolated.
A complete series with fewer than five rows receives `short`, and one
with zero variance receives `constant`. These streams retain descriptive
statistics, including the population standard deviation, and omit lag
tests and charts.

## Read the statistics

For each `ok` stream, `lags` reports the centered ACF and cumulative
Ljung–Box statistic through each lag, up to the smaller of `max_lag`
(default 10) and one fifth of the sample size. The summary reports the
Ljung–Box p-value at the last tested lag and a D’Agostino–Pearson
normality p-value. Both p-values are omitted for fewer than 20 errors.

Use these approximate tests to flag patterns for investigation. The
Ljung–Box reference distribution uses one degree of freedom per lag with
no adjustment for estimated model parameters. Overlapping forecast
windows can induce dependence, and scanning many models or leads creates
multiple comparisons. A large p-value does not establish independence.
