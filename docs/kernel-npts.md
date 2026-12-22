# Forecast demand from comparable dates

Use a nonparametric time series model when past observations from similar
days provide a useful reference for future demand. This example predicts
seven days at a shop where every other week starts with a promotion.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

t = np.arange(84)
promo = (t % 14 < 2).astype(float)
data = pd.DataFrame(
    {
        "unique_id": "shop",
        "ds": pd.date_range("2025-01-06", periods=t.size),
        "promo": promo,
        "known_at": pd.Timestamp("2025-01-01"),
        "y": 22 + 8 * promo + 4 * (t % 7 >= 5) + (t % 3),
    }
)
settings = dict(calendar="weekday", kernel="uniform", decay=0.03)
paths = forecast.probabilistic(
    data,
    {"comparable": forecast.kernel_npts_samples(**settings, seed=14)},
    horizon=7,
    windows=1,
    known=("promo",),
)
print(paths.groupby("sample").prediction.sum().quantile([0.1, 0.9]))

data.loc[data.index[-7:], "y"] = np.nan
result = forecast.run(
    data,
    {"comparable": forecast.kernel_npts(**settings)},
    horizon=7,
    windows=3,
    known=("promo",),
)
print(result.leaderboard)
```

The example assumes the promotion dates were published on January 1.
Use actual publication dates for your own data. The uniform kernel matches
both weekday and promotion status exactly. An unmatched day raises an
error. Switch to a distance kernel for continuous inputs or sparse matches.

## Choose comparable observations

The [GluonTS NPTS model](https://ts.gluon.ai/stable/api/gluonts/gluonts.model.npts.html)
also weights past observations by seasonal and time features. Falak has
its own choices for coordinates, distance and decay. For each forecast
step, start with observations at lags `period`, `2 * period` and subsequent
multiples up to the age limit `window`. Both parameters use steps.

- The default exponential kernel weights a candidate by
  `exp(-sum(weights * abs(difference)))`. The Gaussian kernel uses
  `exp(-0.5 * sum(weights * difference**2))`. Give one positive weight
  for all inputs or a sequence in calendar coordinate order followed by
  the known inputs in the order passed to the model.
- Set `calendar` to a field (`minute`, `hour`, `weekday`, `day`, `month`,
  `quarter`) or `None` for known inputs only. The default `"auto"` uses
  minute for intervals under an hour, hour under a day, weekday under a
  week, day of month under 28 days and month otherwise. Fields use raw
  numeric distances. For circular distances, supply a function of the
  complete `DatetimeIndex` returning sine and cosine columns for each date.
- A custom `kernel(past, current)` gets eligible feature rows in newest
  first order and the current feature vector. Return one nonnegative
  weight per candidate. Each kernel's weights are multiplied by
  `exp(-decay * age)` and normalized per date and series.

Each draw can reuse earlier draws along its own trajectory. For marginal
quantiles use `quantiles=(0.1, 0.5, 0.9)`. For the exact conditional mean
`kernel_npts` propagates earlier means with the same weights. A resampled
value stays within the historical range, so this model can miss a new trend.
