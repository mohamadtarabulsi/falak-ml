# Learn from series that stopped

Stocks get delisted, stores close and products are discontinued. If you drop
them, a model learns from the survivors and its backtest skips every failure.
Set `keep_ended` to train and test on the panel that existed at the time.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = pd.bdate_range("2025-01-01", periods=120)
rng = np.random.default_rng(7)
parts = []
for index in range(12):
    failed = index >= 8
    # Failing companies fall for months, then leave the exchange.
    drift = -0.4 if failed else 0.05
    count = 108 if failed else len(days)
    steps = drift + rng.normal(scale=0.5, size=count)
    parts.append(pd.DataFrame({
        "unique_id": f"stock-{index:02}",
        "ds": days[:count],
        "y": 100 + np.cumsum(steps),
    }))
prices = pd.concat(parts, ignore_index=True)

predictor = forecast.Predictor(5, freq="B", keep_ended=True)
predictor.fit(prices, windows=4)
print(predictor.ended_series)
print(predictor.predict().head())
```

A series has ended when its last value is older than the panel's last date.
With `max_gap`, a pause within that limit is filled instead. An ended series:

- trains every shared model, up to its last value,
- counts in each backtest window it reached, scored only on dates with a
  value, and
- gets no forecast.

`ended_series` lists the last date of each one and the number of windows that
scored it. A window needs enough released rows for every model you compare.
With `known` inputs it also needs the whole horizon, since nobody recorded
inputs after the end.

Prediction ranges are calibrated on the series that were still running when
you called `fit`. The stored file includes the ended rows, so `refit_full`
still learns from them.

If an `update` has no rows for a series, that series has ended. Pass
`refit=True` to train the models again on everything seen so far. To forecast
a series that starts again, call `fit` on all rows.

A model that forecasts all series jointly, such as `varima` or your own
function, can't score a series that stopped. `LivePredictor`,
`StaggeredPredictor` and `adapt_predictor` need a predictor without this
option.

`fit_quantiles` fits its models again in every window. There an ended series
trains and counts in each window that it reached in full, if it has at least
as many earlier rows as the shortest running series has before the first
window. It does not train the models behind the live forecast.
