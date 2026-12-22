# Forecast on integer steps

Some series count cycles, orders or test runs instead of dates. Pass the
distance between observations as `freq` to use these numbers in `Predictor`.

```python
import pandas as pd

from falak_ml import forecast

readings = pd.DataFrame({"ds": range(5, 85, 2), "y": range(40)})
predictor = forecast.Predictor(3, freq=2).fit(readings, preset="fast")
assert predictor.origin == 85
assert predictor.predict()["ds"].tolist() == [85, 87, 89]
```

Every date in the inputs and results is a whole number, including
`available_at`, `known_at`, `origin` and `cutoffs`. `Predictor.from_history`
finds the distance itself. Presets leave out weekday and hour features.
A model from `get_model` and your own forecasting functions see the converted
timestamps. `fit_quantiles` and its result use whole numbers as well.

[Lag tables](lags.md) take the same `freq`. Their `origin`, publication times
and output rows are steps too.

```python
table = forecast.lag_features(readings, lags=[1], freq=2)
assert table["ds"].tolist()[-2:] == [83, 85]
```

The other forecasting functions use a `StepIndex` as shown below.

## Convert the steps yourself

A machine produces one reading every two cycles. Its readings carry cycle
numbers, and the next two observations after cycle 23 are cycles 25 and 27.
Use `StepIndex` to run the pandas forecasting workflow on these labels.

```python
from falak_ml.forecast import StepIndex, run, seasonal

clock = StepIndex(start=5, step=2)
readings = pd.DataFrame({"ds": range(5, 25, 2), "y": range(10)})
result = run(
    clock.encode(readings),
    {"last": seasonal(1)},
    horizon=2,
    windows=2,
    freq=clock.freq,
    ensemble=False,
    select=False,
)
future = clock.decode(result.future)
assert future["ds"].tolist() == [25, 27]
assert future["horizon"].tolist() == [1, 2]
assert future["prediction"].tolist() == [9, 9]
past = clock.decode(result.backtest)
assert past["origin"].tolist() == [17, 17, 21, 21]
assert past["train_end"].tolist() == [15, 15, 19, 19]
```

`start` anchors the grid. Use the same `start` and `step` for every series,
new rows and saved models. The clock uses one synthetic nanosecond per
integer tick. Use models with lag or position features. Weekday, holiday
and physical time effects have no meaningful interpretation on this clock.
Keep encoded dates at nanosecond precision or decode before exporting.

## Respect publication delays

The panel layout converts `ds`, `origin` and `train_end` on the grid.
`available_at`, `known_at` and `static_at` can fall between observations.
Gaps and missing releases remain visible for panel validation. Omitting
`available_at` follows the usual panel default, the last tick before the
next observation. A release at the forecast origin is too late.

For wide [component matrices](components.md), convert the index of the
measurements and both the index and contents of the release matrix.

```python
from falak_ml.forecast import Components

cycles = pd.Index([5, 7, 9, 11], name="ds")
values = pd.DataFrame({"a": [3, 4, 5, 7], "b": [2, 4, 6, 8]}, index=cycles)
releases = pd.DataFrame({"a": [6, 8, 10, 12], "b": [5, 7, 11, 11]}, index=cycles)
series = Components.from_wide(
    clock.encode(values, layout="wide"),
    available_at=clock.encode(releases, layout="releases"),
)
panel = series.to_panel(freq=clock.freq)
history, future = panel.window(clock.stamp(11), 1)
assert clock.decode(history)["ds"].tolist() == [5, 7, 5, 7]
assert clock.decode(future)["ds"].tolist() == [9, 11, 9, 11]
restored = clock.decode(series.available_at, layout="releases")
assert restored["b"].tolist() == [5, 7, 11, 11]
```

Series `b` reports cycle 9 at cycle 11. Both series therefore use data
through cycle 7. Forecast cycle 9 as a bridge before scoring cycle 11.

Use signed 64-bit integers or decimal integer strings. For CSV columns with
blank releases, read them as pandas `Int64` or strings to avoid conversion
to floating point. Choose an anchor near the data so all offsets including
future periods stay within ±(2⁶³ − 1) ticks. Forecast labels must also fit
signed 64-bit integers. [Polars workflows](polars-run.md#forecast-on-integer-periods)
accept an integer frequency directly.
