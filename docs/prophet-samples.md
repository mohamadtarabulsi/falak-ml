# Forecast promotion weeks with Prophet

Run `python -m pip install "falak-ml[prophet]"` and pass the promotion
calendar as a known input. Forecast paths make it possible to estimate the
chance that a week's total exceeds the available stock.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

t = np.arange(84)
promo = (t % 10 < 2).astype(float)
data = pd.DataFrame(
    {
        "unique_id": "store",
        "ds": pd.date_range("2025-01-01", periods=t.size),
        "promo": promo,
        "known_at": pd.Timestamp("2024-12-01"),
        "y": 16 + 0.12 * t + 4 * promo
        + np.random.default_rng(3).normal(size=t.size),
    }
)
model = forecast.prophet_samples(num_samples=500, seed=11)
paths = forecast.probabilistic(
    data, {"promo": model}, horizon=7, windows=1, known=("promo",)
)
totals = paths.groupby("sample").prediction.sum()
print((totals > 185).mean())
```

This backtest uses the last seven days as a holdout. Set the
`known_at` timestamp to the actual publication date of each plan.
For a new forecast, append the future rows with `y` missing and omit
`windows`. Enter dates in the local time of the holiday calendar without
timezone information.

Pass `quantiles=(0.1, 0.5, 0.9)` to return marginal quantiles per date.
For point forecasts use `forecast.prophet`. Both factories support the
same country holidays, custom seasonalities and known regressors.
Logistic growth requires a `cap` and accepts an optional `floor`.

Prophet fits each series separately by optimization. Its
[predictive samples](https://facebook.github.io/prophet/docs/uncertainty_intervals.html)
include changes to the trend and observation noise. Seasonal coefficients
stay fixed. Full Bayesian sampling is unavailable in this interface.
Use `num_samples` to control the number of paths.

Each call draws all series of the panel in sorted ID order from one seeded
stream. Use a positive 32-bit seed and keep the series in the panel the same
to repeat a simulation. Prophet takes its random numbers from NumPy's global
stream. Falak seeds that stream for the draws, puts it back afterwards and
lets one thread draw at a time. Your own code should not call `np.random`
functions in another thread during a forecast. Give it a generator from
`np.random.default_rng` instead.
