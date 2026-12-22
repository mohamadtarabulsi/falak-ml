# Forecast monthly values on a quarterly grid

Use `MIDAS` to keep the individual observations within each period. For
example, January, February and March become three separate targets on
January 1. A model can then use quarterly observations alongside them
without averaging those monthly values. Each predicted quarter expands
back into three months.

The [Darts MIDAS guide](https://unit8co.github.io/darts/generated_api/darts.dataprocessing.transformers.midas.html)
describes this mixed-frequency representation. Falak's transformer works
on [Components](components.md) and retains per-value publication times.
It prepares inputs for a forecaster. It does not estimate a regression or
learn any parameters from later observations.

## Run a forecast and recover monthly dates

The example uses two complete years and repeats each month's value from
one year earlier. The model sees four quarters per cycle.

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import MIDAS, Components, run, seasonal

dates = pd.date_range("2023-01-01", periods=24, freq="MS")
sales = Components(
    np.arange(100, 124),
    dates=dates,
    components=["orders"],
    available_at=dates + np.timedelta64(20, "D"),
)
method = MIDAS("QS", high_freq="MS")
quarters = method.transform(sales)
assert quarters.shape == (8, 3, 1)
assert quarters.to_wide().iloc[0].tolist() == [100, 101, 102]

result = run(
    quarters.to_frame(),
    {"annual": seasonal(4)},
    freq="QS",
    windows=2,
    horizon=1,
    level=None,
    ensemble=False,
    select=False,
)
predicted = Components.from_frame(result.future, value="prediction")
months = method.inverse_transform(predicted)
assert months.dates.equals(pd.date_range("2025-01-01", periods=3, freq="MS"))
assert months.to_wide()["orders"].tolist() == [112, 113, 114]
print(months.to_wide())
```

Each quarter has one forecast origin. A horizon of one quarter covers all
three months, with no refit between months. For several models or backtest
windows, filter to one model and origin before inversion. For sampled
forecasts use `Components.from_samples` to preserve aligned paths.

To include an observed quarterly series, combine it with the stacked
observations and use a joint model such as [vector autoregression](vector.md).
Select only the original slot labels when expanding the predictions.

```python
economic_index = Components(
    [10, 12, 13, 15, 14, 16, 18, 19],
    dates=quarters.dates,
    components=["index"],
    available_at=quarters.dates + np.timedelta64(95, "D"),
)
joint = Components.concat([quarters, economic_index], axis="component")
history, future = joint.to_panel(freq="QS").window(pd.Timestamp("2024-07-01"), 1)
assert history.ds.max() == pd.Timestamp("2024-01-01")
assert future.ds.min() == pd.Timestamp("2024-04-01")
original = method.inverse_transform(joint.select(components=quarters.components))
pd.testing.assert_frame_equal(original.to_frame(), sales.to_frame())
```

## Respect publication times

Every slot keeps its own `available_at` when provided. The April index in
the example is published in July after the cutoff. Falak's panel therefore
ends the shared training set in January and asks the model to bridge the
April quarter. Supply actual publication times whenever observations arrive
late. With no releases, the transformed panel defaults to the final
nanosecond of the low-frequency period. A frame's `ds` alone does not tell
you when all its slots were available.

Slot names end with `::midas:1`, `::midas:2` and so on. Keep all slots of
each series, even if a model sorts them alphabetically. Inversion restores
the numeric slot order and uses the first slot's component order. Fixed
attributes repeat across slots and must agree on inversion. Use the same
frequency pair and timezone for both directions.

## Choose a calendar and handle gaps

- Use period starts on both grids. `MS` to `QS`, `QS` to `YS-JUL`, `D` to
  `W-MON` and `15min` to `h` have constant integer ratios. The named weekday
  starts the week. Unanchored multiples such as `2MS` count from January
  1970. End labels, variable day counts per month, business days and
  misaligned boundaries are rejected.
- The default `partial="raise"` requires all slots in every period.
  `partial="trim"` removes incomplete first and last periods and rejects
  interior gaps. `partial="drop"` keeps only complete periods, so the result
  may be irregular. Neither method fills missing data. Inversion recovers
  retained periods only. Use [calendar repair](calendar-gaps.md) before
  stacking if a regular grid is required.
- `timezone="UTC"` is the default. Pass an IANA name such as
  `"America/New_York"` to group by local starts. Components normalize input
  times to UTC, so supply timezone-aware local timestamps. Ambiguous and
  nonexistent local slots cannot be reconstructed. A spring-forward day
  with only 23 hourly slots is incomplete. Use UTC when every day must have
  24 hours. Local grids across clock changes can be irregular in UTC and
  may then fail the regular grid check in `to_panel`.
