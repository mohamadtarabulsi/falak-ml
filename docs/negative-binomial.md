# Plan for bursts of arrivals

Use negative binomial regression when busy days vary more than a Poisson model
predicts. One model handles the full count, including zeros. If the chance of
any activity has drivers of its own, try a [hurdle model](hurdle.md).

## Forecast daily support tickets and a three-day total

This example predicts how many tickets will arrive around a scheduled release.
The release calendar is published two weeks ahead. For real data, read the same
columns from a CSV with `parse_dates=["ds", "known_at"]`. Record zero for an
observed day with no arrivals and leave future targets blank.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast
from falak_ml.forecast.negative_binomial import (
    negative_binomial_model,
    negative_binomial_quantiles,
    negative_binomial_samples,
)

rng = np.random.default_rng(29)
dates = pd.date_range("2024-01-01", periods=240)
release = (rng.random(len(dates)) < 0.3).astype(int)
release[-3:] = [0, 1, 0]
mu = 2 + 5 * release
tickets = pd.DataFrame({
    "unique_id": "support",
    "ds": dates,
    "y": rng.negative_binomial(2, 2 / (2 + mu)),
    "release": release,
    "known_at": dates - pd.Timedelta(days=14),
})
tickets.loc[237:, "y"] = np.nan

plan = dict(horizon=3, known=("release",))
points = forecast.run(
    tickets, {"nb": negative_binomial_model()}, windows=4, step=3,
    ensemble=False, select=False, level=None, **plan,
)
print(points.future[["ds", "prediction"]])
marginal = forecast.probabilistic(
    tickets, {"nb": negative_binomial_quantiles()}, **plan,
)
print(marginal[["ds", "quantile", "prediction"]])
paths = forecast.probabilistic(
    tickets, {"nb": negative_binomial_samples(samples=2048, seed=123)}, **plan,
)
totals = paths.groupby("sample").prediction.sum()
print(np.quantile(totals, 0.95, method="inverted_cdf"))
```

The example predicts about 2.23, 5.77 and 2.00 tickets. The release day's
90th percentile is 12. The sampled 95th percentile for the three days
together is 24 tickets. Summing within each path preserves the way one
day's arrivals can affect later predictions.

## Choose the forecast for the decision

* `negative_binomial_model()` returns expected counts. A mean can be fractional.
  Each horizon uses its own regression pooled across series.
* `negative_binomial_quantiles()` fits the same direct models and finds the
  smallest integer whose cumulative probability reaches each requested level.
* `negative_binomial_samples()` fits a single one-step model and draws counts
  from it recursively. Each draw updates the lag and rolling features for that
  path, including across any publication gap. The paths condition on fitted
  coefficients and use independent innovations across series. Their marginal
  quantiles can differ from a separate direct fit at longer horizons.

Use the same `lags`, `windows` and `calendar` options as in `regression()`.
Pass `known`, `past`, `static` and `categorical` columns to `run()` or
`probabilistic()`. Keep `known_at` for the time the calendar became available
and `available_at` for the time the measured count was released. Predictors
use only released history at each origin.

## Fit and check the variance

The conditional mean is `mu = exp(intercept + X @ slopes)`. The variance is
`mu + dispersion * mu**2`. Use `dispersion=0` for Poisson or provide a fixed
coefficient up to `1e8`. With the default `dispersion=None`, each fit starts
with a Poisson regression on its training rows. Falak divides the sum of
`(y - mu)**2 - mu` by the sum of `mu**2` from this pilot fit. Estimates below
`1e-10` use the Poisson limit. Flexible fits can underestimate variation.
Check held-out quantile coverage over earlier windows before planning capacity.

The solver standardizes features and minimizes mean negative log likelihood
plus `penalty * sum(slopes**2) / 2`. The default penalty is 0.01 and the
intercept is free. Use unscaled nonnegative integer targets up to `2**52`.
When every training response in a pooled fit is zero, the model predicts zero
with certainty. A single series with no arrivals can still borrow information
from other series in the pool.
