# Know if an order book tells the next move

An order book lists how much people want to buy and sell at each price. When one
side is much larger, the price often moves away from it. This measures how often,
and if that is worth more than it costs to trade.

```sh
falak-ml order-book quotes.csv
```

The file needs one row per update: the time, and the best bid and ask with their
sizes. Deeper levels help if you have them, such as `bid_px_00` to `bid_px_09`. It
works for shares, futures, coins and event contracts, and for several of them in
one file.

## In Python

In this made-up book, the larger side pulls the price. Each fifth update moves it
by one cent.

```python
import numpy as np
import pandas as pd

from falak_ml import markets

rng = np.random.default_rng(0)
count = 20_000
push = pd.Series(rng.normal(size=count)).ewm(span=20).mean() * 3
share = 1 / (1 + np.exp(-push))
up = rng.random(count) < share
step = (rng.random(count) < 0.2) * np.where(up, 0.01, -0.01)
middle = 100 + np.concatenate([[0], step[:-1].cumsum()])
size = rng.gamma(4, 100, count)

book = pd.DataFrame(
    {
        "time": pd.date_range("2026-12-01 09:30", periods=count, freq="s"),
        "bid_price": middle - 0.01,
        "bid_size": size * share,
        "ask_price": middle + 0.01,
        "ask_size": size * (1 - share),
    }
)
found = markets.read_order_book(book)
print(found.report())
```

```text
20,000 updates of the book, usually 1.0 seconds apart.
- The spread is usually 0.020% of the price, and 0.020% or more in the widest twentieth.

Does the book say where the price goes next?
- 1 update ahead, about 1.0 seconds: yes, right 63% of the time (60% to 65%). When it was surest, the price went 0.0011% its way, less than the 0.0200% that it costs to get in and out.
- 10 updates ahead, about 10.0 seconds: yes, right 62% of the time (59% to 64%). When it was surest, the price went 0.0072% its way, less than the 0.0200% that it costs to get in and out.
- 100 updates ahead, about 100.0 seconds: no sign of it, right 51% of the time (46% to 56%).

What this rests on:
- It learned from the first 60% of the updates and was judged by the rest.
- Moves are those of the middle between bid and ask. A cost is one trade in and one out at market.
- Your order also waits in line and moves the price. Neither is in here.
```

The book tells the direction, and trading on it at market still loses money. Real
books can do the same. The signal then helps to pick the moment
for a trade that you want to make anyway.

`found.updates` has the numbers below for each update. Give them to a
[forecast](forecast-exogenous.md) or to [table predictions](tables.md) as inputs.
`found.tests` has every test.

## What it measures

- **spread_bps**: distance between bid and ask, in hundredths of a percent.
- **imbalance**: size at the best bid minus the ask, as a share of both.
  **depth_imbalance** counts every level.
- **micro**: the middle, weighted by the size on the other side.
- **flow**: size that was added to the bid or taken from the ask since the last
  update, minus the opposite ([Cont, Kukanov and Stoikov
  2014](https://doi.org/10.1093/jjfinec/nbt003)).

## How it decides

It learns a line from the first 60% of the updates and predicts the rest. Updates
that follow each other are alike, so the later part is cut into 30 stretches, and
each stretch counts once. With several distances ahead, the chances allow for the
number of tests.

"yes" means that luck looks this good in fewer than 5 of 100 books. In 150
made-up books without any signal, it said yes in 11.

## Limits

- Prices are those of the middle. Your own order waits in line, may not be filled
  and moves the price. Nothing here counts that.
- A pattern from one week can be gone the next. Test it again with newer data.
- To judge trades that you made or simulated, use [skill or
  luck](check-strategy.md).
