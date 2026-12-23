# Find a repeating cycle

A bakery might sell more on weekends. Start with a daily series and ask
whether the sales pattern repeats every seven observations. Use only
the data the bakery had when it placed its order.

```python
import pandas as pd

from falak_ml import forecast

orders = pd.DataFrame(
    {
        "ds": pd.date_range("2025-01-06", periods=84),
        "y": [8, 11, 15, 24, 27, 20, 12] * 12,
    }
)
panel = forecast.prepare(orders)
history, _ = panel.window(panel.dates[56], horizon=7)
found, period = forecast.check_seasonality(history["y"], max_lag=14)
assert found and period == 7
print(f"Cycle every {period} days")
```

For a specific hypothesis, pass `m=7`. Check the boolean before using
the period. When the requested lag misses a peak but another peak
exists, the Darts convention returns `(False, m)`. Other negative
results return `(False, 0)`.

The function accepts a list, a one-dimensional NumPy array or a pandas
Series. Keep a regular observation interval and pass one series at a
time. The function uses positions and ignores timestamps. With several
products, group the released history by `unique_id` first.

## Compare against a forecast you could have made

Estimating a period on the entire dataset before a backtest would let
future observations influence earlier forecasts. Use `auto_seasonal`
inside the backtest to select a period separately for each product and
origin. The forecaster repeats the detected cycle, falling back to the
latest value when the screen finds no period.

```python
results = forecast.run(
    orders,
    {
        "repeat last day": forecast.seasonal(1),
        "repeat detected cycle": forecast.auto_seasonal(max_lag=14),
    },
    horizon=7,
    windows=4,
    ensemble=False,
    select=False,
    level=None,
)
print(results.leaderboard[["model", "mae"]])
```

For this exact weekly pattern the cycle forecast has zero mean absolute
error. On real sales data, compare errors against the last observation
and any known trading calendar. Include an `available_at` column if sales
arrive late. Falak advances each repeated cycle across unpublished dates
before scoring the requested horizon.

## How the screen works

The screen adapts
[Darts 0.48.1](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/utils/statistics.py#L41-L137).
It computes autocorrelations from centered observations, dividing each
lagged product sum by the total sum of squares. A period must be a
strict positive peak relative to both neighboring lags. Falak checks the
upper bound too, using one additional observation lag when available.
For example, `max_lag=24` can detect a daily cycle in hourly data.
With `n` observations, the largest possible interior peak is `n - 2`.

For each candidate, the Darts rule multiplies a Bartlett factor by
the mean autocorrelation plus a normal quantile times the variance
of the autocorrelations. Lag zero and the extra neighbor are excluded
from that threshold. The search stops at the first qualifying peak.
A shorter harmonic can therefore win over a stronger longer cycle.

Treat this as a way to propose candidate periods. Trends, noisy series
and short histories can produce misleading peaks. The default
`alpha=0.05` sets the normal quantile and does not establish a 5%
false alarm rate. Inspect several cycles and compare held-out predictions
before choosing the model.
