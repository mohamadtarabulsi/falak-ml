# Find prices that move together

Two shares of the same industry can part for a while and come back together. Many
prices can also depend on one force, so that holding several of them helps less
than it seems. This measures both.

```sh
falak-ml together prices.csv
```

The file needs a date and either one column per price, or a name and a price per
row. It compares as many as 60 prices that share at least 300 days.

## In Python

Of these six made-up prices, B follows A and comes back to it.

```python
import numpy as np
import pandas as pd

from falak_ml import markets

rng = np.random.default_rng(1)
count = 1500
market = rng.normal(0, 0.006, count)
moves = market + rng.standard_t(5, (6, count)) * 0.008
logs = moves.cumsum(axis=1)
gap = pd.Series(rng.normal(0, 0.01, count)).ewm(alpha=0.06, adjust=False).mean()
logs[1] = 0.8 * logs[0] + gap * 10

prices = pd.DataFrame(100 * np.exp(logs.T), columns=list("ABCDEF"))
prices.insert(0, "date", pd.bdate_range("2021-01-04", periods=count))
found = markets.prices_together(prices)
print(found.report())
```

```text
6 prices over 1,500 steps until 2026-10-02.

How they move together:
- One common force explains 37% of the movement now. It was less on 9% of the days before.
- An equal mix of all moves 0.76% per step. One of them alone moves 1.19%.
- Most alike: A and B (0.85). Least alike: B and E (0.18).

Pairs whose gap closes again:
- A and B: A moves 1.24% with each 1% of B. Half of a gap is gone after 10 steps. Now A is 0.9% too cheap, 0.4 times the usual gap.
- 15 pairs were tested.

What this rests on:
- Relations come from the first 60% of the steps, and pairs are judged by the rest. Of all the pairs named, about one in 20 is still luck.
- A pair can part for good, such as after a merger. Trading both sides costs the spread and fee four times.
```

`found.pairs` has every pair with its test, `found.likeness` the correlations, and
`found.days` how strong the common force was over time.

## How it tests pairs

Among 28 pairs without any relation, some look like one by luck. So the days are
split. The first 60% find the relation of each pair, and only pairs that look good
there are judged on the rest ([Engle and Granger
1987](https://doi.org/10.2307/1913236)). The more pairs are judged, the stricter it
gets ([Benjamini and Hochberg
1995](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)).

In 150 made-up tables of eight prices without any pair, it named one in 9 of them. In 60
tables with a real pair whose gaps halve in ten days, it found the pair in 50.

## What it says about all of them

- **One common force.** The share of all movement that the strongest force explains
  over the last 60 days ([Kritzman and others
  2011](https://doi.org/10.3905/jpm.2011.37.4.112)). When it is high, prices tend to
  fall together.
- **Moves that fit together badly.** How unusual the moves of a day are together,
  given how the prices moved before ([Kritzman and Li
  2010](https://doi.org/10.2469/faj.v66.n5.3)).

## Limits

- A relation can end for good, such as after a merger or new debt.
- A gap that closes isn't a profit yet. You pay for four trades, and may borrow
  shares. Test your rule with those costs, then ask if it is [skill or
  luck](check-strategy.md).
