# Find the chance that a price ends above a level

Will the coin be above 100,000 on Friday? Will the index close above 6,000? This
gives the chance, tests the same question on the past, and tells what a contract
that pays on it is worth after its fee.

```sh
falak-ml level-chance coin.csv --level 100000 105000 --until "2026-12-31 17:00"
falak-ml level-chance coin.csv --level 100000 --ahead 15 --quote 42 --fee 0.07
```

The file needs one price over time, by day, hour or minute. `--ahead` counts rows
of the table. `--quote` takes the price of a contract that pays 1 if the price ends
at the level or above.

## In Python

```python
import numpy as np
import pandas as pd

from falak_ml import markets

rng = np.random.default_rng(2)
steps = rng.standard_t(5, 5000) * 0.0005
minutes = pd.date_range("2026-12-01", periods=5000, freq="min")
prices = pd.DataFrame(
    {"time": minutes, "price": 90_000 * np.exp(np.cumsum(steps))}
)
last = prices["price"].iloc[-1]
found = markets.level_chance(
    prices, [last + 100, last + 500], ahead=15, quotes=[45, 12], fee=0.07
)
print(found.report())
```

```text
The price was 95,412 on 2026-12-04 11:19:00. The end is 15 steps later, about 2026-12-04 11:34:00.

95,512: 34% to end there or above, and 55% to close there or above at some point before.
- The same question at 200 earlier times: it said 33% on average and 39% happened. That fits.
- At 45 cents, no is worth 9.6 cents more than it costs. That is less than the 12 cents by which this chance may be wrong.

95,912: 2% to end there or above, and 2% to close there or above at some point before.
- The same question at 200 earlier times: it said 2% on average and 2% happened. That fits.
- At 12 cents, no is worth 9.5 cents more than it costs, fee included, if this chance is right. Others who trade it may know more than its past.

What this rests on:
- The price is as likely to rise as to fall. How far it goes comes from how rough it is now and what it did on such days.
- Read the rules of a contract. Many settle on a mean of several prices, or on another source.
```

`found.levels` has the chances, the test and what each side is worth.
`found.replay` has each earlier time.

## How it works

It plays out the way to the end 20,000 times, as [price risk](price-risk.md) does.
Then it goes back to as many as 200 earlier times, sets a level as far away as
yours for how rough the price was then, and asks again with only what was known.
What it said should happen as often as it said.

A contract is called worth more than its cost only if the difference is larger
than what the past test can't rule out as an error. The fee is rate × price ×
(1 − price), which many exchanges for event contracts use. Look up the rate of
yours.

## Limits

- The price is taken as likely to rise as to fall. Over months that is wrong for
  shares, which rise on average, and the test shows it.
- The price of a contract also holds what others know, such as news. A chance that
  differs from it is a reason to check, not to buy. Collect such chances with what
  happened, and [check if they are honest](check-chances.md).
- Fees rounded up to a cent and the gap between bid and ask cost extra.
- Hours that are always rough, such as the opening, aren't treated on their own.
