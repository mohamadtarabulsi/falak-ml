# How much stock covers a week across two stores?

Each sample represents one possible week across both stores. In one
scenario all 100 orders arrive at the east store on Monday. In the other
they arrive at the west store on Sunday. Both scenarios require 100 units.
Add the stores and dates **within each sample** before taking a quantile.

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import Components

dates = pd.date_range("2025-01-06", periods=7)
values = np.zeros((7, 2, 2))
values[0, 0, 0] = 100
values[6, 1, 1] = 100
orders = Components(values, dates=dates, components=["east", "west"])

weekly = orders.sum(axis="component").sum(axis="time")
assert weekly.quantile(0.95).to_array().item() == 100
assert orders.quantile(0.95).to_array().sum() == 190
```

The second calculation adds separate interpolated 95th percentiles. It
loses the link between store and day. Use joint paths when that link
matters. Equal numbers of draws alone do not imply paired scenarios.

## Choose the axis

Each operation keeps all three axes, setting the reduced axis to length
one. Each result carries the latest explicit release among its inputs.

| Axis | What one output cell summarizes | Labels and attributes |
| --- | --- | --- |
| `"sample"` (default) | Equally weighted paths for one date and component | Preserved |
| `"time"` | One component and path through all dates | Last date, original attributes |
| `"component"` | All components for one date and path | Single label `aggregate`, no static attributes |

Use `sum`, `mean`, `min`, `max`, `median` or `quantile(q)` with a named
`axis`. Quantiles interpolate linearly between adjacent order statistics.
`std` and `var` use the population divisor by default. Use `ddof=1` to
divide by the axis length minus one. `skew` and `kurtosis` return population
skewness and excess kurtosis. A constant input has zero standard deviation,
so these last two methods raise `ValueError` for that input.

## Shift dates without releasing a target early

A one-day lead labels the January 3 observation as January 2. At the start
of January 3 only the original January 1 and 2 observations are available.
The forecast must bridge the unpublished observation.

```python
import pandas as pd

from falak_ml.forecast import Components

dates = pd.date_range("2025-01-01", periods=5)
daily = Components([1, 2, 3, 4, 5], dates=dates)
lead = daily.shift(-1, freq="D")
history, bridge = lead.to_panel().window(dates[2], 1)
assert history["y"].tolist() == [1, 2]
assert bridge["ds"].tolist() == [dates[1], dates[2]]
assert daily.cumsum().to_array().ravel().tolist() == [1, 3, 6, 10, 15]
assert daily.diff(periods=2).to_array().ravel().tolist() == [2, 2, 2]
```

`shift(periods, freq=...)` moves dates forward for positive periods and
backward for negative periods on a complete UTC calendar. Omit `freq` for
an inferable frequency with at least three dates. Missing release metadata
defaults to the final nanosecond of the original period. A shifted value
is released at the later of its original publication and its new timestamp.

`cumsum()` tracks the latest release in each running total. `diff(n=1,
periods=1)` repeats a difference over the specified number of rows,
dropping the first `n * periods` rows. Only contributing rows can delay
the difference. These two operations use row order even on irregular
calendars and preserve unspecified release metadata.
