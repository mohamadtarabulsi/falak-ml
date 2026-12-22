# Fit calendar features on each series' own history

When two stores report sales on different dates, the longer history can
change the scale or position assigned to the shorter one. Use
`fit_series_encoder` to learn an anchor, center and scale separately for
each store. Use [SequentialEncoder.fit](encoders.md) to share one set of
statistics across all stores instead.

## Forecast after restarting a process

Store A stops a week before B. Generate tomorrow's features for each store,
then compare ridge regression with the seasonal baseline on each store's
final two days.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from falak_ml import forecast

history = pd.concat(
    [
        pd.DataFrame(
            {
                "unique_id": store,
                "ds": pd.date_range("2025-01-01", periods=count),
                "y": range(count),
            }
        )
        for store, count in [("A", 35), ("B", 42)]
    ],
    ignore_index=True,
)
recipe = forecast.SequentialEncoder(position=True, cyclic=["weekday"])
encoder = forecast.fit_series_encoder(history, recipe, validation_windows=16)
with TemporaryDirectory() as directory:
    path = Path(directory) / "stores.json"
    encoder.save(path)
    restored = forecast.SeriesEncoder.load(path)

tomorrow = history.groupby("unique_id").tail(1).drop(columns="y")
tomorrow["ds"] += pd.Timedelta(days=1)
encoded = pd.concat(
    [restored.transform(history), restored.future(tomorrow)],
    ignore_index=True,
)
result = forecast.run_independent(
    encoded,
    {"ridge": forecast.regression(calendar=False)},
    known=restored.columns,
    horizon=1,
    windows=2,
    level=None,
    select=False,
)
ridge = result.future.query("model == 'ridge'")
assert sorted(ridge.ds) == sorted(tomorrow.ds)
print(ridge[["unique_id", "ds", "prediction"]])
```

The encoder holds out 16 dates per store. This leaves 14 dates for
regression training with published features before the two evaluation dates.
The numbers depend on the lag depth and forecast horizon. Fitting the encoder
on the entire history first would make its features unavailable for earlier
training examples. For a rolling refit, fit again on each training prefix.

## Understand the cutoff

- Supply a regular grid for each ID, a common frequency and explicit
  `available_at` timestamps for delayed labels. Each series defaults to the
  next grid date as its exclusive publication cutoff. Pass `origin` for a
  common cutoff. All input labels must have been published by then.
- `validation_windows` reserves blocks of `block_size` steps at each series'
  own end. The encoder omits any earlier labels still pending at the start
  of those blocks. With `scale=False`, position zero marks the last date
  actually used for fitting.
- Inspect `restored["A"].known_at` for the last release used by A.
  `transform` and `future` preserve any later `known_at` already on a row.
  Use `past=True` on `transform` only for observed channels.
- Future rows require `unique_id` and `ds`. Any subset of fitted IDs works.
  New IDs require fitting their own histories. The versioned JSON archive
  supports built-in features only and is limited to 32 MiB.
