# Find out if a trading strategy is skill or luck

Try enough ideas on old prices and one of them looks brilliant by luck. This
tells you how likely that is, from a file with your results.

```sh
falak-ml check-strategy trades.csv --tried 20
```

Count every idea you tried in `--tried`, including those you dropped. That
number changes the answer more than anything else.

## What the file can hold

It works for stocks, crypto, futures, options and event contracts, since only
the results matter.

| Your file | What it reads |
| --- | --- |
| Results by day | A column such as `return` or `pnl`. Several columns are several strategies |
| Trades | The profit of each trade, on the day it ended |
| Trades without a profit | Entry and exit price, side and size. It works out the profit |
| Value of an account | A column such as `equity` or `nav`, turned into daily returns |

Name the columns with `--returns` and `--date` if it picks the wrong ones.

## In Python

Here 20 strategies are pure noise. The best of them still looks good.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(0)
days = pd.bdate_range("2024-01-01", periods=500)
noise = {f"strategy_{n}": rng.normal(0, 0.01, 500) for n in range(20)}
data = pd.DataFrame({"date": days, **noise})

found = forecast.check_strategy(data)
print(found.report())
```

```text
strategy_17, the best of 20, may only be lucky. Don't risk money on it yet.
- Chance that it is more than luck: 59%, after 20 ideas and 500 periods. 95% is a usual bar.
- Sharpe ratio per year: 1.56. Worst fall from a peak: 0.1264.
- It would take about 1,367 periods as good as these to be convincing.
- Picking the best of the 20 on half of the time gave one of the worse ones in the other half in 66% of the splits. Pure luck gives 50%.
- Results: 20 columns. Dates: date.
- This holds only if the results are after costs, and if the rules never saw these days. Count every idea you dropped too.
```

`found.table` has one row per strategy and `found.days` its results per day.
`found.convincing` is true from a chance of 95%.

## How it decides

- **Chance that it is more than luck.** The [Deflated Sharpe
  Ratio](https://doi.org/10.3905/jpm.2014.40.5.094) compares the result with the
  best that luck would give after as many tries.
- **Results that follow each other.** They count as fewer days, since they prove
  less.
- **Best of several.** It splits the time into halves in 70 ways and looks
  whether the best strategy of one half stays good in the other. This is the
  [probability of backtest overfitting](https://doi.org/10.21314/JCF.2016.322).
- **Lucky days.** It says so if five days made all of the profit.

We ran it on made-up strategies with 500 days each. Without any skill, 2% to 6%
passed, depending on how the results jump or follow each other. With 20 tries,
about 1% did. A real strategy with a Sharpe ratio of 2 a year passed 89% of
the time, and one with 1 passed 41% of the time. Two years are often too short
to prove a modest skill.

## What it can't see

- **Costs.** Take fees and the spread off first. [Score after
  costs](after-costs.md) does that for a forecast.
- **Rules that were made on the same days.** Test on days that the rules never
  saw. `falak_ml.forecast.TrialLog` [counts what you try](trial-log.md) while you
  work.
- **A market that changes.** A good past promises nothing.
