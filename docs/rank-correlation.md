# Check that a model ranks stocks correctly

A stock picker buys the best few names, so the order of the forecasts
matters more than their size. `rank_correlation` compares the order of the
forecasts with the order of the outcomes on every date. Traders call the
average the information coefficient.

These made-up stocks share one market move a day and carry a tenth of
yesterday's return into today.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(1)
days = pd.bdate_range("2024-01-01", periods=300)
returns = rng.normal(0, 0.02, (300, 50))
for day in range(1, 300):
    returns[day] += 0.1 * returns[day - 1]
returns += rng.normal(0, 0.01, (300, 1))
data = pd.DataFrame(
    {
        "unique_id": np.repeat([f"S{k:02}" for k in range(50)], 300),
        "ds": np.tile(days, 50),
        "y": returns.T.ravel(),
    }
)
result = forecast.backtest(
    data,
    {"ridge": forecast.lag_regression(lags=(1, 2))},
    horizon=3,
    windows=120,
    step=1,
    freq="B",
)
ranking = forecast.rank_correlation(result, target="change")
print(ranking.summary.round(3).to_string(index=False))
```

A correlation of 1 means a perfect order and 0 means no skill. The model
ranks tomorrow slightly better than chance. By the second day the edge is
gone, so holding longer adds cost without skill.

- `daily` holds one correlation per date, ready to plot.
- `positive` is the share of dates above zero.
- `p_holm` allows for overlapping forecasts and for every model and lead in
  the table. In simulations of forecasts without skill, one to five days
  ahead over 40 to 250 dates, 4% to 7% of the runs fell below 0.05. With
  20-day forecasts over 250 dates it was 10%, so ask for more dates there.
- Leave `target` at its default for prices. Falak then ranks each change
  from the last released price, because ranking prices only shows which
  stocks are expensive.
- Dates where a model gives every stock the same forecast have no order, so
  they are left out. `n_origins` counts the others.

A good ranking can still lose money. [Subtract trading costs](after-costs.md)
next.
