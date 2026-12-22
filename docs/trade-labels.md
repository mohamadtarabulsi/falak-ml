# Label trades by their first exit

"Up or down in ten days" ignores the stop that would have closed the trade
on day two. `label_events` marks each trade by what happens first: its
profit target, its stop or its time limit.

```python
import pandas as pd

from falak_ml.labels.events import label_events

bars = pd.DataFrame(
    {
        "unique_id": "AAA",
        "ds": pd.to_datetime(["2025-03-03", "2025-03-04", "2025-03-05"]),
        "open": [99.0, 101.0, 80.0],
        "high": [101.0, 102.0, 81.0],
        "low": [98.0, 99.0, 78.0],
        "close": [100.0, 101.0, 79.0],
    }
)
trades = pd.DataFrame({"unique_id": ["AAA"], "ds": bars["ds"][:1]})
labeled = label_events(trades, bars, profit=0.04, stop=0.02, holding=10)
print(labeled[["barrier", "exit_at", "exit_price", "return"]])
```

The trade buys at 100 with a stop at 98. On March 5 the stock opens at 80,
so the stop fills at 80 and the trade loses 20%. Without an `open` column
the same trade would show a loss of 2%, because the bar alone does not say
where trading began.

- `holding=10` counts bars. Pass a `timedelta` to count elapsed time.
- Add `side`, `price`, `profit` or `stop` columns to the trades to set them
  one by one, for example a stop scaled to recent volatility.
- A bar that touches both barriers counts as a loss and sets
  `double_touch`. Shorter bars show which came first.
- A trade still open when its bars end keeps a missing label. Leave it out
  of training.

## Decide which signals to take

A second model can learn when a trading rule tends to work. The rule picks
the side, and the label says whether its trade reached the target. This is
[meta-labeling](https://en.wikipedia.org/wiki/Meta-Labeling).

These made-up prices follow yesterday's direction, but only on days with
heavy volume.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from falak_ml.cv.walkforward import CombinatorialPurgedSplitter

rng = np.random.default_rng(7)
days = pd.bdate_range("2015-01-01", periods=2500, tz="UTC")
volume = rng.normal(size=2500)
moves = rng.normal(0, 0.01, 2500)
for day in range(1, 2500):
    if volume[day - 1] > 0.5:
        moves[day] += 0.01 * np.sign(moves[day - 1])
close = 100 * np.exp(np.cumsum(moves))
opening = np.r_[100, close[:-1]]
bars = pd.DataFrame(
    {
        "unique_id": "AAA",
        "ds": days,
        "open": opening,
        "high": np.maximum(opening, close) * 1.002,
        "low": np.minimum(opening, close) * 0.998,
        "close": close,
    }
)
trades = bars[["unique_id", "ds"]].assign(
    side=np.where(moves > 0, 1, -1), volume=volume
)
labeled = label_events(trades, bars, profit=0.01, stop=0.01, holding=5)
labeled = labeled.dropna(subset="label")

splitter = CombinatorialPurgedSplitter(
    n_groups=5,
    n_test_groups=1,
    purge=pd.Timedelta(0),
    embargo=pd.Timedelta(5, "D"),
)
folds = splitter.as_sklearn(labeled["ds"], label_ends=labeled["exit_at"])
won = labeled["label"].eq(1)
chance = cross_val_predict(
    LogisticRegression(), labeled[["volume"]], won, cv=folds,
    method="predict_proba",
)[:, 1]
print("every signal", round(won.mean(), 3))
print("chance above 55%", round(won[chance > 0.55].mean(), 3))
```

Trades overlap, so a random split would train on outcomes that were still
open during the test period. Passing `exit_at` as `label_ends` removes them.

Before trading the filter, [subtract your costs](after-costs.md) and
[log every version you tried](trial-log.md).
