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
2. Apply any log or Box-Cox transform. Try the seasonal lag first if
   `season_length` exceeds one, then try lag one. Each trial needs at least
   eight observations and three full lag lengths per series at that stage.
3. Keep a lag if it reduces population variance by more than half for a
   strict majority of series. Each series gets one vote. Run the next
   trial on the result. Apply scaling last if requested.

This heuristic can miss seasonal patterns on short or heterogeneous panels.
Compare validation errors with explicit lags or `differences=()` to judge
whether it helps. Forecasts and scores use original target units. Sparse
direct forecasts may train intermediate leads to invert differences.

Inspect `differences` on the prepared data or fitted model. Skipped refits,
updates, transfer, subsets and saved models retain that sequence. If the
most recent values needed to undo a retained difference have yet to arrive,
prediction raises an error. For persistently delayed targets, choose
available lags with differencing disabled.
