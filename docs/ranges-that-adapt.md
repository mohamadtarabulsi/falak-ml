# Keep the ranges of a live forecast honest

A range says how far off a forecast may be. A 90% range should hold the outcome
9 times out of 10. Ranges set at training go stale when demand gets more or
less predictable. [LivePredictor](live-predictor.md) corrects them as outcomes
arrive.

Fit with `windows=5` or more, so that the first ranges have past errors to
start from. Then predict and update as usual, and ask for `ranges()`.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast
from falak_ml.forecast.live_predictor import LivePredictor

noise = np.random.default_rng(3).normal(size=90)
noise[63:] *= 5  # From day 63 on, sales jump around five times as much.
sales = pd.DataFrame(
    {"ds": pd.date_range("2025-01-01", periods=90), "y": 100 + noise}
)
predictor = forecast.Predictor(horizon=2).fit(
    sales[:60], {"last week": forecast.seasonal(7)}, windows=8
)
live = LivePredictor(predictor)
for day in range(60, 90):
    live.predict()
    live.update(sales[day : day + 1])
live.predict()

rows = live.ranges(level=0.9)
print(rows[["origin", "ds", "lower", "upper"]].iloc[[0, -2]].round(1))
print(live.range_report())
```

```text
       origin         ds  lower  upper
0  2025-03-02 2025-03-02   97.4  104.2
60 2025-04-01 2025-04-01   87.5  123.9
46 of 59 outcomes (78%) were inside their 90% ranges. Ranges are 5.8 times as
wide as at the start, because recent errors were larger than on past dates.
```

## What you get

- `live.ranges(level=0.9)` returns every issued forecast with `lower`, `upper`,
  the `actual` outcome once known, and whether it was `inside`. The rows with
  the last `origin` are the current forecast.
- `live.range_report()` says how often the ranges held, and why they are now
  wider or narrower.
- Ranges never use an outcome before it is known. The range of an old forecast
  stays the one you saw on that day. `save` and `load` keep them.

## How the ranges are set

1. **Recent errors.** The usual error of each series and step ahead is
   measured again at every forecast. The last windows count most, and ten
   windows halve the weight.
2. **Help from the other series.** A series with few errors is pulled toward
   what is typical for all series.
3. **Hits and misses.** A miss makes the next ranges of that series and step
   about 2% wider. A hit makes them about 0.2% narrower at 90%.

## What to watch out for

- Right after a sudden jump, ranges miss too often until the first new errors
  are known. In our simulation of a threefold jump, 90% ranges held about 62%
  of the outcomes in the first ten days, 88% in the next twenty and 94% after
  that. Fixed ranges stayed near 43%.
- On 28 public datasets with simple forecasts, 90% ranges held 89% of the
  outcomes on average, and 82% on the hardest one. Fixed ranges held 80%, and
  46% on the hardest one.
- Ranges hold on average over dates. They don't promise 90% for every single
  day or product.
