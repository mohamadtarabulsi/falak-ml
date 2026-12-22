# Benchmark forecast quantiles

Compare a new model against simple predictions with uncertainty. The four
baselines need only a released target history. They ignore covariates.
This example holds out four weeks of daily demand. Each forecast waits
for a one-day reporting delay, so the first scored day is two steps past
the last available observation.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=98)
data = pd.DataFrame({
    "unique_id": "bakery",
    "ds": dates,
    "available_at": dates + pd.Timedelta(1, "D"),
    "y": 30 + 12 * (dates.day_of_week >= 5) + np.arange(len(dates)) % 5,
})
models = {
    name: forecast.baseline_quantiles(name, quantiles=[0.1, 0.5, 0.9])
    for name in ("naive", "seasonal_naive", "average", "seasonal_average")
}
rows = forecast.probabilistic(data, models, horizon=7, windows=4)
assert rows.bridge.eq(1).all()
print(forecast.distribution_scores(rows))
live = forecast.probabilistic(data, models, horizon=7)
print(live[live.model == "seasonal_average"].head(6))
```

Choose the cycle in observations. For monthly data with an annual cycle,
pass `period=12` to either seasonal method and `freq="MS"` for month starts
to `probabilistic`. The default seasonal period is seven.

| Method | Median | Other quantiles |
| --- | --- | --- |
| `naive` | Last value | Gaussian errors with scale equal to the root mean square of successive differences times the square root of the step |
| `seasonal_naive` | Repeat the last cycle | Same calculation with differences one cycle apart and a step multiplier of `sqrt(1 + step // period)` |
| `average` | Historical median | Empirical quantiles with linear interpolation over the history |
| `seasonal_average` | Historical median at that phase | Empirical quantiles at that phase, pooling all observations for unseen phases |

In this table, step one follows the last published target. It includes
any publication gap. At exactly one complete period, the seasonal naive
scale already increases by a factor of `sqrt(2)`. The method uses plain
naive forecasts if fewer than two seasonal differences are available.
With a single observation, every quantile repeats its value.

Average models here return quantiles, so the 50th percentile can differ
from an arithmetic-mean point forecast. Empirical baselines do not extrapolate
beyond the observed range. Gaussian intervals can include negative values.
Both give marginal quantiles for each date. For nonnegative integer paths
and cumulative demand, see [demand scenarios](intermittent-paths.md).

## Reference

The formulas adapt AutoGluon 1.6.4's
[naive forecast](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/local/abstract_local_model.py)
and [average models](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/local/naive.py).
A direct comparison on eight seeded histories of lengths 2 to 127, four
seasonal periods, 21 steps and seven levels matched all 11,760 reference
quantiles. Falak requires complete finite panels and checks that every
training target was released strictly before the issue date.
