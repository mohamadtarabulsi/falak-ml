# Transform individual measurements

Use `Components.map` when each observation has its own conversion. For example,
a meter may change units on a known date. Pass `with_time=True` to receive the
observation date and the value for each component and simulated path.

```python
import math

import numpy as np
import pandas as pd

from falak_ml.forecast import Components

dates = pd.date_range("2025-01-01", periods=4)
readings = Components(
    [1400, 1100, 1.25, 1.5],
    dates=dates,
    components=["meter"],
    available_at=dates.to_numpy()[:, None] + pd.Timedelta(8, "h"),
)
change = pd.Timestamp("2025-01-03")
kwh = readings.map(
    lambda date, value: value / 1000 if date < change else value,
    with_time=True,
)
np.testing.assert_allclose(kwh.to_array().ravel(), [1.4, 1.1, 1.25, 1.5])
pd.testing.assert_frame_equal(kwh.available_at, readings.available_at)

logged = kwh.map(math.log1p)
np.testing.assert_allclose(logged.map(math.expm1).to_array(), kwh.to_array())
```

Timestamps are in UTC with the timezone removed. The callback receives a
Python float and must return one finite real scalar per input. It should be
pure. Reading later observations in a closure or applying parameters fitted
on future data can leak information despite the publication timestamps.
For functions that depend on recent values, use
[trailing windows](component-rolling.md) to track every input's release.
A NumPy function such as `np.log` runs on all cells at once. For simple
arithmetic, scalar operators on `Components` avoid a Python call per cell.
