# Change the forecast frequency

Use `resample` to total daily sales by month, average hourly prices by
local day, or roll many simulated paths into weekly forecasts. It accepts
[Components](components.md) or long rows with `ds`, `y` and optional
`unique_id`, `sample` and `available_at`. It returns `Components` with
explicit release times, preserving component order, static attributes
and sample identity. Only `y` is resampled. Read external fixed columns
with `Components.from_frame(data, static=["region"])` first.

## Forecast monthly sales

Suppose one February sale was posted on March 1. A forecast issued at the
start of March must project February as well as March.

```python
import pandas as pd

from falak_ml.forecast import resample

days = pd.date_range("2024-01-01", "2024-03-31")
sales = pd.DataFrame({"ds": days, "y": 4, "available_at": days})
sales.loc[45, "available_at"] = pd.Timestamp("2024-03-01")
monthly = resample(sales, freq="D", to="MS", method="sum")
assert monthly.to_frame().y.tolist() == [124, 116, 124]

panel = monthly.to_panel(freq="MS")
train, future = panel.window(pd.Timestamp("2024-03-01"), horizon=1)
assert train.y.tolist() == [124]
assert future.ds.dt.month.tolist() == [2, 3]
```

Each timestamp starts a period, including for anchored weeks. A
`W-THU` week starts at Thursday midnight and runs through Wednesday.
Each aggregate becomes available at the last release among its inputs
for that series. This includes `first` and `last`. Without publication
times, inputs are released one nanosecond before the next period begins.
The forecast origin must be strictly later than the release.

| Goal | Method | Calculation |
| --- | --- | --- |
| Sum units sold | `sum` | Total of the source periods |
| Average equal-weight observations | `mean` | Arithmetic mean |
| Opening or closing level | `first`, `last` | First or last observation |
| Extremes | `min`, `max` | Lowest or highest observation |
| Hold a price | `repeat` | Same level in each smaller period |
| Allocate a budget | `distribute` | Equal shares over smaller periods |

Expansion uses actual period counts, including leap days. A child value
is available at the later of its parent's release and its own start.
Allocating a monthly total to days cannot reveal that total early.
`max_cells` limits expansion to five million output values by default,
counting all components and samples.

## Aggregate draws before taking quantiles

An early peak and a late peak can produce identical weekly demand.
Aggregate each coherent sample path before computing weekly percentiles.

```python
import numpy as np
from falak_ml.forecast.components import Components

paths = Components(
    [[70, 0], [0, 70]] + [[0, 0]] * 5,
    dates=pd.date_range("2025-01-02", periods=7),
    axes=("time", "sample"),
)
weeks = resample(paths, freq="D", to="W-THU", method="sum")
draws = weeks.to_samples(origin="2025-01-02", model="sales")
assert draws.prediction.tolist() == [70, 70]
assert np.quantile(draws.prediction, 0.95) == 70
```

## Calendar rules

- All series need one complete shared source grid. Incomplete output
  periods at either end raise an error by default. Use `partial="trim"`
  to discard those periods. [Handle interior gaps](calendar-gaps.md)
  before conversion.
- Use ticks dividing a day, such as `15min`, `h` or `D`, or single
  weeks, month starts, quarter starts and year starts such as `W-MON`,
  `MS`, `QS-FEB` and `YS-JUL`. Each coarse period must contain whole
  source periods. Weekly totals cannot determine monthly totals.
- The default calendar is UTC. For local days set
  `timezone="America/New_York"` and pass time-zone-aware timestamps or
  UTC instants. Local days can contain 23 or 25 hours. Output labels are
  naive UTC instants. Across daylight saving changes, local midnights
  may violate the regular UTC spacing required by `to_panel(freq="D")`.
  Use a UTC calendar for a regular UTC forecasting grid.

For readers coming from
[Darts resampling](https://unit8co.github.io/darts/generated_api/darts.timeseries.html#darts.timeseries.TimeSeries.resample),
choose the source and destination frequencies and the aggregation or
expansion rule explicitly. For separate intra-period features see
[MIDAS](midas.md).
