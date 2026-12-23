# Inspect a forecast against released outcomes

Use `explore_forecast` to review decisions for one forecast origin. A shared
cursor shows the median, prediction interval, reported outcome and capacity
risk for the same date across locations. Press **w** to jump to the largest
absolute error among released outcomes. Scroll over a panel to zoom every
time axis together. Press **r** to restore the full range.

Run `python -m pip install "falak-ml[diagnostics]"` and use an interactive
Matplotlib backend for the controls. In a notebook with ipympl installed, run
`%matplotlib widget` before importing pyplot. Keep the explorer object alive
while the figure is open. A headless backend still supports `select`, the
summary tables and `review.figure.savefig("forecast.png")`.

## Compare sales with capacity

Run this example from the project root. The store reports each day's total
one day later. The review on April 4 at noon can score sales through April 3.
The forecast uses only dates before March 31.

```python
import matplotlib.pyplot as plt
import pandas as pd

from falak_ml import forecast

sales = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
history = sales[sales.ds < "2025-03-31"]
observed = sales[sales.ds >= "2025-03-31"].copy()
observed["available_at"] = observed.ds + pd.Timedelta(1, "D")

draws = forecast.probabilistic(
    history,
    {"forest": forecast.forest_samples(samples=256, seed=42)},
    horizon=7,
)
review = forecast.explore_forecast(
    draws,
    actuals=observed,
    as_of="2025-04-04T12:00:00Z",
    level=0.8,
    threshold={"east": 81, "west": 123},
)
print(review.select("2025-04-03").round(2).to_string())
print(review.summary.round(2))
plt.show()
```

The crosses highlight misses outside the central 80% interval. The April 3
median for west is 112 and its reported sales are 113. The signed error is
−1. Each location has four reported days with three inside the interval.
Four observations give a quick check and leave considerable uncertainty
about longer-run coverage.

## Read the diagnostics

- `review.select(date)` sets the cursor to an exact forecast timestamp.
  `review.details` returns all rows indexed by `unique_id` and `ds`.
- Supply a single `threshold` or one for each displayed series. The
  `exceedance` column gives the fraction of draws strictly above that limit.
  `expected_excess` averages the extra units needed over **all** draws,
  including zero when the limit suffices.
- `review.summary` reports observed counts, mean absolute error, signed
  bias and interval coverage on available outcomes. Mean interval width
  uses all forecast dates. The intervals describe individual series and
  dates. They do not measure simultaneous coverage.
- `review.disconnect()` removes the handlers without closing the figure.

## Bring your own forecasts

Pass a [sample path table](joint.md) from one model and origin with at
least two complete draws. You can also pass a stochastic `Components`
object, including paths inverted by a [component pipeline](component-pipeline.md).
Use `components=["west"]` to review a subset. To score external data,
supply a table with unique `unique_id`, `ds` pairs and a numeric `y` column
or deterministic `Components`. Missing reports can be omitted. For paths
with an embedded `actual` column omit the separate `actuals` argument.

With `as_of`, each actual needs an `available_at` timestamp. Only reports
released strictly earlier enter the chart or any returned table. A forecast
origin after the cutoff is rejected. For `Components` paths, each selected
forecast needs a release timestamp before the cutoff. Timestamps normalize
to UTC. Omit `as_of` for a retrospective review using every supplied label.
