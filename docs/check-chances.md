# Find out if stated chances are honest

If a market, a model or a person says 70%, it should happen seven times in ten.
This compares what was said with what happened.

```sh
falak-ml check-chances markets.csv
```

The file needs one row per event, with the chance and whether it happened. Chances
can be shares, percent or cents. It works for prices of prediction markets,
scores of a model, such as the risk of a loan, and forecasts of a person.

It finds both columns by their names. Name them with `--chance` and `--outcome`
if it picks the wrong ones.

## In Python

These prices are too sure of themselves. What costs 90 cents happens less often
than that.

```python
import numpy as np
import pandas as pd

from falak_ml import tables

rng = np.random.default_rng(0)
price = rng.uniform(2, 98, 600).round()
real = 50 + 0.7 * (price - 50)
happened = np.where(rng.uniform(0, 100, 600) < real, "yes", "no")
data = pd.DataFrame({"yes_price": price, "result": happened})

found = tables.check_chances(data)
print(found.report())
```

```text
The chances are off. They are too close to 0% and 100%.
- They tell the rows apart: Brier score 0.217 against 0.250 if every row got the same chance.
- Said 8%, happened 10% of 60 times (range 4% to 19%).
- Said 18%, happened 30% of 60 times (range 20% to 41%).
- Said 29%, happened 38% of 60 times (range 28% to 50%).
- Said 40%, happened 47% of 60 times (range 36% to 58%).
- Said 49%, happened 52% of 60 times (range 40% to 63%).
- Said 58%, happened 53% of 60 times (range 42% to 64%).
- Said 67%, happened 62% of 60 times (range 50% to 72%).
- Said 76%, happened 72% of 60 times (range 61% to 81%).
- Said 85%, happened 62% of 60 times (range 50% to 72%).
- Said 94%, happened 87% of 60 times (range 77% to 93%).
- Chances: yes_price. What happened: result.
- Rows about the same event count as one. Keep one of them, or this looks surer than it is.
```

`found.table` holds the bands and `found.honest` the verdict.

## How it decides

It makes two tests: whether the chances are too high or too low on average, and
whether they are too close to 0% and 100%, or to 50% ([Spiegelhalter
1986](https://doi.org/10.1002/sim.4780050506)). Together they raise a false alarm
in about 5% of honest lists.

The Brier score is the mean squared distance between the chance and what
happened. Lower is better.

## What it can't see

- **Rows that belong together.** Ten contracts on the same game are one event.
  Keep one of them, or the result looks surer than it is.
- **A profit.** Prices can be off by less than the fees and the spread. [Test the
  trades themselves](check-strategy.md).
