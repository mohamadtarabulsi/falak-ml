# Choose differences from released targets in Polars

A weekly difference lets a model learn changes from the same day last
week. If the level is already stable, differencing can add noise. Use
`differences="auto"` with `fit_polars`, `preprocess_polars`, `polars_cv` or
`polars_run` to choose a common sequence for the panel at each fit.

```python
import numpy as np
import polars as pl

from falak_ml import forecast

days = np.arange(60)
data = pl.DataFrame({
    "unique_id": ["east"] * len(days),
    "ds": days,
    "y": 60 + 0.5 * days + (days % 7) * 3,
})
result = forecast.polars_run(
    data.lazy(),
    freq=1,
    horizon=(1, 3),
    windows=5,
    differences="auto",
    season_length=7,
    lags=(1, 7),
)
assert result.fitted.differences == (7,)
print(result.leaderboard)
print(result.future)
```

## How the rule works

1. Take the training history up to the forecast origin, applying
   `max_history` if set. Only values released strictly before that origin
   qualify. Any gaps among these targets make the fit skip differencing.
2. Apply any log or Box-Cox transform. For each series compare two ways to
   guess the values of the next season: repeat last season, or repeat the
   latest value. The better one names the lag, `season_length` or one. The
   season needs three full cycles in every series, lag one needs eight rows.
3. A series votes for its lag if the changes have less than half the variance
   of the levels, and against differencing otherwise. Falak differences the
   panel if a strict majority wants to, by the lag with more votes. A tie goes
   to the season. Apply scaling last if requested.

The rule never takes two differences. After a seasonal one, lags as model
inputs already carry the recent level, and a second difference mostly adds
noise. It can miss seasonal patterns on short or heterogeneous panels, and all
series share one choice. [`forecast.transform`](transforms.md) chooses for each
series by itself. Compare validation errors with explicit lags or
`differences=()` to judge whether it helps. Forecasts and scores use original
target units. Sparse direct forecasts may train intermediate leads to invert
differences.

Inspect `differences` on the prepared data or fitted model. Skipped refits,
updates, transfer, subsets and saved models retain that sequence. If the
most recent values needed to undo a retained difference have yet to arrive,
prediction raises an error. For persistently delayed targets, choose
available lags with differencing disabled.
