# Trailing summaries over paired scenarios

A warehouse has two sections. In each simulated path, compute two days of
total demand across both sections. Then find the 90th percentile across the
paths, keeping the dependence between locations and days.

```python
import numpy as np
import pandas as pd
from falak_ml.forecast import Components

days = pd.date_range("2026-01-01", periods=4)
paths = Components(
    [
        [[1, 8], [9, 2]],
        [[1, 2], [9, 4]],
        [[3, 4], [7, 6]],
        [[5, 8], [5, 6]],
    ],
    dates=days,
    components=["north", "south"],
)
totals = paths.sum(axis="component").rolling(2, "sum")
np.testing.assert_array_equal(
    totals.to_array()[:, 0, :], [[20, 16], [20, 16], [20, 24]]
)
np.testing.assert_allclose(
    totals.quantile(0.9).to_array().ravel(), [19.6, 19.6, 23.6]
)
assert totals.dates.equals(days[1:])
```

By default, a window includes its output timestamp. Width counts
observations, even on irregular calendars. The result normally starts
with the first full window. Use `paths.rolling(7, min_periods=1)` for
a growing average until seven rows are available.

Use `mean` (default), `sum`, `min`, `max`, `median`, `quantile` with
`q`, `var` or `std` with optional `ddof`, `skew`, or `kurtosis`.
The [definitions](component-reductions.md) match the full-axis summaries.
A constant window has undefined skew and kurtosis and raises a value error.
The time for `std`, `var`, `skew`, `kurtosis`, `median` and `quantile`
hardly grows with the width. The first four never subtract rows that left
the window, so one huge value doesn't spoil the windows after it.

## Check which observations are usable

A delayed report holds back every rolling value it contributes to. Once the
report leaves the window, new summaries can arrive earlier. A training panel
still needs an unbroken published prefix.

```python
observed = Components(
    [4, 7, 8, 2],
    dates=days,
    available_at=[days[0], days[3], days[2], days[3]],
)
average = observed.rolling(2, min_periods=1)
assert average.available_at["series"].tolist() == [days[0]] + [days[3]] * 3
history, future = average.to_panel().window(days[3], 1)
assert history["y"].tolist() == [4.0]
assert future["ds"].tolist() == list(days[1:])
```

Components without explicit releases keep the default release convention
when converted to a panel. For feature columns that must exclude the current
row, use [lagged window transforms](window.md).

## Expanding and exponential windows

Use `include_current=False` to end a window one observation before its
output date. For example, extract the running total, the exponentially
weighted average and the recent range of prior daily demand. Each path
stays paired across dates and sections.

```python
north = paths.expanding("sum", include_current=False)
smoothed = paths.ewm(alpha=0.5, adjust=False, include_current=False)
ranges = paths.rolling(2, np.ptp, include_current=False)
assert north.dates.equals(days[1:])
assert ranges.dates.equals(days[2:])
np.testing.assert_allclose(north.to_array()[:, 0, 1], [8, 10, 14])
np.testing.assert_allclose(smoothed.to_array()[:, 0, 1], [8, 5, 4.5])
np.testing.assert_allclose(ranges.to_array()[:, 0, 1], [6, 2])
```

Both `rolling` and `expanding` accept a custom function. It receives an
independent, read-only vector in time order for one component and draw.
Return one finite real number. Functions should depend only on that
vector. A custom function in `expanding` scans every prefix in full. The
named methods don't.

For `ewm`, specify one of `alpha`, `span`, `com` or `halflife` in
observation units. The default weighted mean normalizes by the sum of
the available weights. Use `adjust=False` to initialize a recursive mean
from the first observation. Weighted sums require `adjust=True`.
Dispersion methods `var` and `std` begin at the second observation
unless you choose `bias=True`.

Expanding and exponential windows retain the latest publication across
all included dates. An explicitly dated lagged summary is available no
earlier than its output date. If publication times were omitted, a panel
uses the end of the output period. The convention is conservative when
only past observations enter the summary.
