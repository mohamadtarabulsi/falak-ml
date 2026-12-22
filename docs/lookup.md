# Forecast recurring events

If promotions move between weekdays, the last promotion can be a more
useful comparison than the same weekday last week. Match on one numeric
event code or a tuple of known columns. Falak searches separately within
each series, so two stores never share a prior sales observation.

```python
import numpy as np
import pandas as pd
from falak_ml.forecast import run
from falak_ml.forecast.lookup import lookup_lag_features, lookup_regression

t = np.arange(67)
promo = np.isin(t % 11, [2, 6, 9]).astype(int)
orders = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=len(t)),
    "y": np.where(t < 64, 100 + t % 7 + 25 * promo, np.nan),
    "promo": promo,
    "known_at": pd.Timestamp("2024-12-01"),
})
print(lookup_lag_features(orders, by=["promo"], lags=[1, 2]).tail())

models = {
    "promotion": lookup_regression(
        by=["promo"], lookup_lags=[1, 2], strategy="stacked", drop=False
    )
}
result = run(orders, models, known=["promo"], horizon=3, windows=5)
print(result.leaderboard)
print(result.future)
```

- Rank 1 selects the latest matching date, rank 2 the preceding match.
  A late release takes its place in date order when it arrives.
  Both promotion and ordinary days match previous days of their own kind.
- `lookup_lag_features` returns raw target units. The decision for a query
  date is that date for `lead=1`, the previous period for `lead=2`, and so
  on. The query keys, source keys and source target must all be published
  strictly before the decision. Missing results are NaN. Set `available_at`
  for delayed targets and `known_at` to the latest release of the event keys.
- Pass the original data to `run`, `backtest` or `predict`. Each model rebuilds
  the lookups from its own released training prefix. All forecast leads,
  including any steps bridging a publication delay, share that fixed prefix.
  The standalone feature table instead evaluates a moving decision for
  each date, so joining it as a future input can leak later observations.
- All event columns must be declared in `known`. By default they serve only
  as keys. Use `drop=False` to include their numeric values as predictors.
  Missing matches become zero with a separate presence indicator. Lookup
  values follow the same per-series scaling as ordinary target lags.
- `strategy="direct"` fits one regressor per lead. `"stacked"` includes lead
  number in one joint fit. The model accepts the ordinary `regression` lag,
  window, smoothing, calendar and custom transform options.

The callable refits on every invocation. It does not support
`fit_regression`, model archives or resuming from a saved fit.
