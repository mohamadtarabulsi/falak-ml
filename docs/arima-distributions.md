# Forecast intervals and complete paths with ARIMA

Use `arima_quantiles` to estimate the range of a single day's outcome.
For the range of a weekly total, simulate each week with `arima_samples`
and sum within each path before calculating percentiles. A shock on Monday
can affect the forecast for Tuesday.

## Check interval coverage on held-out days

Here a shop reports sales two days late and schedules promotions two weeks
in advance. Replace the example frame with a regular panel in the same
format to evaluate your own series.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(7)
dates = pd.date_range("2025-01-01", periods=120)
promo = rng.integers(0, 2, size=len(dates))
sales = 100 + 15 * promo + rng.normal(size=len(dates)).cumsum()
data = pd.DataFrame(
    {
        "unique_id": "shop",
        "ds": dates,
        "y": sales,
        "available_at": dates + pd.Timedelta(days=2),
        "promo": promo,
        "known_at": dates - pd.Timedelta(days=14),
    }
)
data.loc[data.index[-7:], "y"] = np.nan

bands = {
    "fixed": forecast.arima_quantiles((0, 1, 1)),
    "selected": forecast.auto_arima_quantiles(period=7, validation=7),
}
history = forecast.probabilistic(
    data, bands, known=("promo",), horizon=7, windows=4
)
print(forecast.distribution_scores(history))
```

The default probabilities are 0.05, 0.5 and 0.95. Compare the observed
coverage at each quantile to its requested probability. Four windows
illustrate the workflow. Use more origins to estimate coverage reliably.

The fixed model accepts the same `order`, `seasonal_order`, `constant`
and `max_iter` as `arima`. The automatic versions select an order per
series by mean absolute error over the last `validation` released targets,
then refit on all released targets at each origin. The search, fit and
Gaussian median match `auto_arima` for the same inputs. Both the backtest
and the inner order search replay target and regressor publication times.
See [automatic ARIMA](statistical.md) for the metadata needed on direct
calls with regressors.

## Estimate the total for next week

```python
model = forecast.arima_samples(
    (0, 1, 1), method="bootstrap", num_samples=2000, seed=7
)
paths = forecast.probabilistic(
    data, {"fixed": model}, known=("promo",), horizon=7
)
totals = paths.groupby(["unique_id", "sample"])["prediction"].sum()
print(totals.groupby(level="unique_id").quantile([0.05, 0.5, 0.95]))
```

The seven blank targets mark the forecast week. The model also simulates
the two preceding days whose sales have yet to arrive. Those days affect
path uncertainty and are excluded from the total. Every supplied
`known` feature must have a `known_at` timestamp strictly before the
forecast origin, including on days inside the reporting gap.

To select orders automatically for paths, use
`forecast.auto_arima_samples(period=7, num_samples=2000, seed=7)`.
The default `method="gaussian"` draws independent normal innovations.
The bootstrap resamples centered fitted innovations with replacement.
Both feed each draw through the fitted moving-average, autoregressive and
integration filters. Each series has its own random stream. The seed
reproduces the paths for a fixed panel. Cross-series shocks are independent.

## What determines interval width?

The native conditional least-squares fit discards initial lag residuals.
For Gaussian forecasts the innovation scale is the root mean square of
the remaining residuals. With impulse weights ψ from the fitted filters,
the variance at lead h is σ² times the sum of ψ² from lag 0 through h−1.
For a random walk, uncertainty in standard deviation units grows as √h.

These distributions condition on the selected order, fitted coefficients
and supplied promotion schedule. They omit parameter and schedule
uncertainty. The bootstrap also treats innovations as exchangeable.
Check held-out errors for changing variance. Use
[empirical paths](paths.md) to sample historical forecast errors instead.

The tests compare a regression with integrated errors against a filtered
[statsmodels SARIMAX](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html)
at fixed coefficients and seasonal variances against its
[impulse responses](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAXResults.impulse_responses.html).
The native forecasts require only the standard forecasting dependencies.
