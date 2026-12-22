# How much does a model improve on a baseline?

Use `forecast.compare` to estimate the change in mean absolute error (MAE)
against a reference model. The gap is **candidate MAE minus reference MAE**.
Negative values favor the candidate. The gap and its interval use the
same units as the target.

## Compare weekly forecasts

This example simulates daily demand with a trend, a weekly cycle and
random noise. Both models predict the next seven days every two days.
[Install the forecasting extra](install.md#install-from-github) to follow along.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

t = np.arange(180)
noise = np.random.default_rng(8).normal(0, 2, len(t))
data = pd.DataFrame(
    {
        "ds": pd.date_range("2024-01-01", periods=len(t)),
        "y": 100 + 0.4 * t + 7 * np.sin(2 * np.pi * t / 7) + noise,
    }
)
models = {"last_week": forecast.seasonal(7), "ridge": forecast.regression()}
rows = forecast.backtest(data, models, horizon=7, windows=40, step=2)
result = forecast.compare(rows, reference="last_week", block_size=5)
print(result.round(3).to_string(index=False))
```

```text
model reference  n_origins  mae_gap  lower  upper
ridge last_week         40   -1.133 -1.352  -0.91
```

On these synthetic data, Ridge reduced MAE by about 1.13 units per day.
The 95% interval suggests a reduction of 0.91 to 1.35 units. If the
interval includes zero, both a tie and a difference are plausible.

For a decision made seven days in advance, compare just the seventh day.

```python
day_seven = rows.loc[rows["horizon"] == 7]
print(forecast.compare(day_seven, reference="last_week", block_size=5))
```

You can also pass the `backtest` attribute of a `forecast.run` result.
Each model needs exactly one forecast per origin, series and selected lead.
The target dates, observed values and any release times must agree.

## Which forecast calls the direction more often?

Use the same backtest to compare **up, down and flat** calls. A forecast
misses when its direction differs from the observed direction. Both
directions use the last value available for training at that origin.
Every lead uses that same value, even when outcomes arrive late.
A flat call requires exact equality.

```python
moves = forecast.compare(
    rows, reference="last_week", block_size=5, direction=True
)
print(moves.round(3).to_string(index=False))
```

```text
model reference  n_origins  miss_rate_gap  lower  upper
ridge last_week         40         -0.136 -0.164 -0.107
```

Here Ridge missed the direction 13.6 percentage points less often than
the weekly baseline. The bootstrap interval suggests a reduction of
10.7 to 16.4 percentage points. The gap and bounds are fractions.

The `reference` argument names the baseline model. The `reference` column
in `rows` holds the last training value, shared across all models and
leads for each series and origin. To optimize automatic model selection
for direction as well, set `direction=True` when calling `forecast.run`.

## Choose the block size before looking at scores

All series and leads forecast at a single origin move together in each
bootstrap draw. Each origin gets equal weight, as does every series and
lead within it. Overlapping windows can share outcomes. Here one observed
day occurs in up to four consecutive windows, so a block of five origins
covers that overlap. Consider longer blocks when errors persist longer.
Use at least twice as many origins as the block size, preferably many more.

The [paired comparison](../src/falak_ml/comparison.py) samples
consecutive origins with replacement, wrapping from the last to the first.
It uses 5,000 draws by default. Set `resamples`, `confidence` and `seed`
to change the draw count, interval level and random seed. The interval
conditions on the recorded predictions and assumes the loss gaps have
roughly stable behavior over time. Each interval covers one comparison.
After screening many models, confirm your choice on fresh dates.
