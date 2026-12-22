# Count everything you tried

Test enough ideas on the same prices and one will look brilliant by
luck. The Deflated Sharpe ratio corrects for that, but only if you count
every idea, including the ones you dropped last month. A `TrialLog` keeps
the count for you in a file.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(4)
days = pd.bdate_range("2024-01-01", periods=250)
prices = pd.DataFrame(
    {
        "unique_id": "AAA",
        "ds": days,
        "y": 100 * np.exp(rng.normal(0, 0.01, size=250).cumsum()),
    }
)
bars = prices.rename(columns={"y": "close"})

folder = TemporaryDirectory()
log = forecast.TrialLog(Path(folder.name) / "trials.db")
with log:
    predictor = forecast.Predictor(1, freq="B").fit(prices, windows=60)
    rows = predictor.validation_predictions()
    traded = forecast.score_after_costs(rows, bars, spread=0.001)

print(log.table()[["kind", "model", "origins", "mae"]])
best = traded.returns[traded.summary.model[0]]
print("trials", log.count)
print("chance of real skill", round(log.deflated_sharpe(best), 2))
print("days needed", log.periods_needed(best))
print("overfitting", log.overfitting())
folder.cleanup()
```

Keep the real file next to your research, not in a temporary folder. Open
it with the same path each time and the count continues.

## What counts as a trial

Inside the `with` block the log records every model that `backtest`,
`run`, `tune`, a `Predictor`, a predictor search or a Polars backtest
scores, plus every rule passed to `score_after_costs`.

- The same settings count once. Running them again, renaming the model or
  adding a day of data doesn't raise the count.
- Models and trading rules multiply. Three models with two rules make six
  strategies you could have picked.
- Changing the spread or the fee isn't a new trial.
- Add ideas from outside the library with `log.add("name", settings)`.
  Include `returns` to use them in `overfitting`.

Work sent to Ray, Spark or Dask isn't recorded. Add those trials yourself.

## Read the answers

| Call | Answer |
| --- | --- |
| `deflated_sharpe(returns)` | Chance that the Sharpe ratio is above what luck alone gives the best of `count` trials. Many researchers ask for 0.95. |
| `periods_needed(returns)` | Periods of history before that chance reaches 0.95 at the same Sharpe ratio. `None` if the strategy lost money. |
| `overfitting()` | How often the best strategy in one half of the history lands in the bottom half in the other. Near 0.5 means picking the best told you nothing. |

An honest count makes a strict test. A good strategy can fail it for
years because there isn't enough history to rule out luck.

## Entries can't be edited

The file rejects updates and deletions. Each entry also carries a hash of
the entries before it, so reading the log raises an error if someone
changed or removed one with another tool. Somebody who rewrites the whole
file can still fool you, so back it up or keep it in version control.
