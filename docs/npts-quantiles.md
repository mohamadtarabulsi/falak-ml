# Exact quantiles from comparable dates

For items sold in whole units, a median of 2.5 can be hard to interpret.
The nonparametric time series (NPTS) quantile models select observed
values directly. A requested 90th percentile is the smallest quantity
whose cumulative probability reaches 90%. This calculation uses the
model's full discrete distribution and requires no random seed.

## Compare two demand forecasts

The first model uses the last four observations for the same weekday.
The second also requires a match on a promotion indicator. The example
assumes the promotion schedule was available before the first sale.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast
from falak_ml.forecast.npts_quantiles import kernel_npts_quantiles
from falak_ml.forecast.npts_quantiles import npts_quantiles

t = np.arange(84)
promo = (t % 14 < 2).astype(int)
data = pd.DataFrame(
    {
        "unique_id": "shop",
        "ds": pd.date_range("2025-01-06", periods=len(t)),
        "promo": promo,
        "known_at": pd.Timestamp("2025-01-01"),
        "y": (t % 3) + 8 * promo + 4 * (t % 7 >= 5),
    }
)
settings = dict(window=28, quantiles=(0.1, 0.5, 0.9))
result = forecast.probabilistic(
    data,
    {
        "weekday": npts_quantiles(period=7, **settings),
        "promotion": kernel_npts_quantiles(kernel="uniform", **settings),
    },
    known=("promo",),
    windows=3,
    horizon=7,
)
print(result.pivot_table(index=["model", "ds"], columns="quantile",
                         values="prediction").head(10))
```

Use `npts_quantiles` for fixed seasonal phases. It ignores regressors.
Use `kernel_npts_quantiles` for [calendar and feature
similarity](kernel-npts.md). An exact match requires at least one eligible
observation. For continuous features, the exponential and Gaussian kernels
give nearby values more weight. Supply actual publication dates in
`known_at` and set `available_at` for delayed sales reports.

## How recursive forecasts work

Suppose the last two observations were 0 and 10, and the model samples
uniformly from the preceding two dates. Day one assigns 50% probability
to each value, so its median is 0. Day two can select the observed 10
or reuse the distribution for day one. It therefore assigns 75% probability
to 10 and has a median of 10. Each later step mixes earlier distributions
in the same way, including dates skipped due to a reporting delay.

The output describes individual dates. For totals over a delivery period,
use `npts_samples` or `kernel_npts_samples` with `quantiles=None` and sum
each simulated path before taking percentiles. Adding daily quantiles can
misstate aggregate risk.

NPTS assigns zero probability to quantities outside the observed support.
An all-zero history therefore yields only zeros. Check empirical coverage
on held-out dates when demand changes. For long histories with many
distinct values, set `window` to limit the number of observations and
earlier forecast distributions held in memory.
