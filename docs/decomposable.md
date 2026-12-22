# Forecast with trend, seasonality and scheduled events

Use `forecast.decomposable()` to estimate how much of a forecast comes from
long-term growth, repeating calendar patterns and known events. Each series
gets its own coefficients. The model refits from released data at every
forecast origin.

## Estimate a promotion effect

This example creates 112 days of sales and a seven-day promotion schedule.
Sales growth slows on February 1. The schedule was published in December,
so every backtest can use it. Inspect the `events` column on April 25 to
see the estimated lift.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

t = np.arange(119)
promo = (t % 10 == 5).astype(int)
growth = 100 + 0.15 * t - 0.1 * np.maximum(t - 31, 0)
sales = growth + 4 * np.sin(2 * np.pi * t / 7) + 14 * promo
data = pd.DataFrame(
    {
        "ds": pd.date_range("2024-01-01", periods=len(t)),
        "y": sales,
        "promo": promo,
        "known_at": "2023-12-01",
    }
)
data.loc[112:, "y"] = np.nan

model = forecast.decomposable(
    changepoints=["2024-02-01"], seasonalities={"weekly": 2}
)
result = forecast.run(
    data,
    {"calendar": model},
    known=("promo",),
    horizon=7,
    windows=8,
    ensemble=False,
    select=False,
)
print(result.leaderboard)

panel = forecast.prepare(data, known=("promo",))
history, future = panel.window(panel.next_date, 7)
parts = model.components(history, future, freq=panel.freq)
print(parts.round(2))
```

On April 25 the model predicts 123.50 sales, including 12.71 from the
promotion. The example generated a lift of 14. The default penalty shrinks
the estimated effect toward zero.

For holidays, add one numeric indicator per holiday type and list each
column in `known`. Include the schedule through the forecast horizon. Set
`known_at` to the latest time the row's inputs became known. Every value
must be available strictly before the forecast origin. A regressor that
never varies in training contributes zero, even for a future event.

Use `available_at` to record delayed sales reports. Always pass the two
frames from `panel.window` to `components` so the panel checks release times.
For delayed reports the component table starts at the first unreleased date.
The runner returns only the requested horizon in `result.future`.

## Adjust the fit

- **Trend.** A straight line can change slope at each changepoint while
  staying continuous. The last slope extends into the future. The default
  uses up to eight evenly spaced training dates in the first 80% of the
  window. Use zero for a straight line or give dates fixed before evaluation.
  Only dates strictly inside the training window enter the fit. At least
  two released dates are required.
- **Calendar.** Each harmonic adds a sine and cosine pair based on elapsed
  UTC days. Automatic selection requires two cycles of history and enough
  sampling resolution. The daily and weekly cycles use up to three harmonics
  each, the yearly cycle (365.2425 days) up to six. Override with a mapping
  such as `{"weekly": 2, 30.5: 3}` or use `{}` to turn off seasonal effects.
  Each harmonic must span more than twice the shortest training interval.
- **Shrinkage.** The fit minimizes squared errors plus squared slope changes
  weighted by `trend_penalty` (0.1) and squared calendar and event coefficients
  weighted by `effect_penalty` (1.0). The intercept and initial slope are
  unpenalized. Time spans zero to one in training. Each event column is
  divided by its largest absolute training value. Zero penalties require an
  identifiable fit.

## Read the components

The sum of `trend`, `seasonal` and `events` gives a value `s` on the fitting
scale. The `prediction` column always uses the original units.

| Mode | Training targets | Prediction |
| --- | --- | --- |
| `"additive"` (default) | Any finite value | `s` |
| `"multiplicative"` | Strictly positive | `exp(s)` |
| `"logistic"` | Strictly inside `bounds=(low, high)` | `low + (high - low) / (1 + exp(-s))` |

In multiplicative mode, `exp(events)` is an estimated multiplier. The model
back-transforms the log forecast without a mean bias correction. In logistic
mode the full forecast saturates at the fixed bounds and the components
measure changes in log odds. Choose bounds from known limits such as capacity
before backtesting.
