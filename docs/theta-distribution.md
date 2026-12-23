# Forecast a weekly total with Theta

A high rental count on Monday can change the forecast for Tuesday.
Use `theta_samples` to estimate a weekly total and `theta_quantiles` for
individual days. Both fit the same [Theta variants](theta.md) at each issue
date, using the available history of each series.

## Compare weekly uncertainty with and without dependence

Download the UCI Bike Sharing dataset as `/tmp/bike-validation.zip` using
the [daily benchmark instructions](daily-benchmark.md#reproduce-the-comparison).
In this example each count arrives two days later. The forecast uses
counts released strictly before the issue date, so the model simulates
two unreported days before the seven days of interest.

```python
from zipfile import ZipFile

import numpy as np
import pandas as pd

from falak_ml import forecast
from falak_ml.forecast.theta import fit_theta
from falak_ml.forecast.theta_distribution import (
    theta_quantiles,
    theta_samples,
)

with ZipFile("/tmp/bike-validation.zip") as archive:
    with archive.open("day.csv") as source:
        days = pd.read_csv(source, parse_dates=["dteday"])

rentals = pd.DataFrame(
    {
        "ds": days.dteday,
        "y": days.cnt,
        "available_at": days.dteday + pd.Timedelta(2, "D"),
    }
)

model = theta_samples(period=7, num_samples=3000, seed=7)
paths = forecast.probabilistic(rentals, {"weekly": model}, horizon=7)
totals = paths.groupby("sample").prediction.sum()
print(totals.quantile([0.1, 0.5, 0.9]))
gap = int(paths.bridge.iloc[0])
origin = paths.origin.iloc[0]
fit = fit_theta(rentals.loc[rentals.available_at < origin, "y"], period=7)
cov = fit.covariance(7 + gap)[gap:, gap:]
print(gap, totals.std(), np.sqrt(cov.sum()), np.sqrt(np.trace(cov)))
```

The 10th, 50th and 90th percentiles of 3,000 weekly totals were about
5,530, 13,052 and 20,365 rentals. For a fixed model, the variance of a sum
equals the sum of **all** entries in its covariance matrix.

| Weekly uncertainty estimate | Standard deviation in rentals |
| --- | ---: |
| Empirical standard deviation of simulated totals | 5,752 |
| Conditional standard deviation from the full covariance | 5,681 |
| Using only daily variances and assuming independence | 3,019 |

Slice the covariance **after** propagating the two unseen days. Their
innovations still affect the week. For short horizons, `fit.covariance(h)`
gives a square matrix. For longer horizons, summing paths avoids creating
that matrix. To simulate from a single fit use `fit.sample(h, seed=7)`,
which returns one row per lead and one column per path.

## Check daily interval coverage on later weeks

Continue with the same data. Predict 52 nonoverlapping weeks. Use the
first 26 weeks to adjust daily bands separately for each lead, counting
only calibration outcomes released before that issue. Evaluate on the
last 26 weeks, July 3 through December 31, 2012.

```python
model = theta_quantiles(period=7, quantiles=(0.1, 0.5, 0.9))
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
    print(bands.actual.between(left, right).sum(), (right - left).mean())
print(bands.ds.min(), bands.ds.max())
```

| Daily 80% interval | Days inside | Coverage | Mean width in rentals |
| --- | ---: | ---: | ---: |
| Gaussian | 135 of 182 | 74.2% | 2,483 |
| Conformalized | 141 of 182 | 77.5% | 3,161 |

The correction covered six more days on this split and still fell short
of 80%. It adjusts daily bounds only. Evaluate weekly totals separately
before relying on their intervals.

## What the model simulates

- Each lead receives a Gaussian innovation with variance equal to the
  fitted one-step error variance on the seasonally adjusted scale.
  The level updates on every path. DSTM and DOTM also update the trend
  using that path's observations. Seasonal effects restore the units.
- `fit.quantiles(h, quantiles=(0.1, 0.9))` uses the analytical marginal
  variance and returns one column per probability. The covariance uses
  the response to a unit innovation at each lead. The
  [tests](../tests/test_forecast_theta_distribution.py) recompute levels
  and trends from all earlier observations to check the recurrence.
- Draws condition on the selected model, parameters and seasonal effects.
  Values can be fractional or negative. Series receive independent
  streams in sorted ID order. Keeping the panel and seed fixed reproduces
  the draws. Sample IDs link dates within one forecast origin only.
