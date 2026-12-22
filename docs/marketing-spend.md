# See what ad spend brings and split it better

`spend_effect` reads one row per day or week with sales and the spend of each
channel. It splits sales into what each channel brought and what would have come
anyway. Each channel gets its own delay, since an ad can still work next week,
and its own curve, since the second dollar brings less than the first.

This example makes two years of weekly sales. TV brings about 1.5 per unit
spent and radio about 0.5.

```python
import numpy as np
import pandas as pd

from falak_ml import effects

rng = np.random.default_rng(0)
weeks = pd.date_range("2024-01-01", periods=104, freq="W-MON")
data = pd.DataFrame({
    "ds": weeks,
    "tv": rng.gamma(4, 25, 104),
    "radio": rng.gamma(4, 15, 104),
})


def works(spend, keep, half, top):
    """Carries some spend over to the next weeks and levels it off."""
    felt = np.zeros(len(spend))
    for week, amount in enumerate(spend):
        felt[week] = (1 - keep) * amount + keep * felt[max(week - 1, 0)]
    return top * felt / (felt + half)


added = {
    "tv": works(data["tv"], 0.5, 100, 300),
    "radio": works(data["radio"], 0.2, 60, 60),
}
season = 80 * np.sin(2 * np.pi * np.arange(104) / 52)
data["sales"] = 900 + season + sum(added.values()) + rng.normal(0, 25, 104)
for name, sales in added.items():
    print(name, "truly returns", round(sales.sum() / data[name].sum(), 2))

result = effects.spend_effect(data, ["tv", "radio"], "sales")
print(result.report())
```

```text
tv truly returns 1.48
radio truly returns 0.49
Spend on tv and radio brought about 23.5% of sales (90% range 10.9% to 42.8%).

Return over all spend, counting delayed sales:
- tv: 1.95 back per 1 spent (90% range 0.907 to 3.69). The next 1 spent brings about 0.909.
- radio: 1.07 back per 1 spent (90% range 0.0656 to 3.32). The next 1 spent brings about 0.587.

Test on later periods: the usual error is 29.4 with spend and 40 without it.

Watch out:
- These numbers come from watching, not from an experiment. If you spend more when you expect to sell more anyway, the returns look too high, and nothing in the data shows it.
- A channel is assumed never to lower sales, so its range stays above zero even if it does nothing.
- To be sure, switch a channel off in some regions with plan_region_test and pass the result as known.
```

```python
columns = ["channel", "return", "return_low", "return_high", "next_return"]
print(result.channels()[columns].round(2).to_string(index=False))
print(result.split().round(1).to_string(index=False))
```

```text
channel  return  return_low  return_high  next_return
     tv    1.95        0.91         3.69         0.91
  radio    1.07        0.07         3.32         0.59
channel   now  suggested  sales_change   low  high  chance
     tv  96.8      119.5          19.0  13.1  25.9     1.0
  radio  59.0       36.3         -15.2 -45.9  -0.8     0.0
  total 155.8      155.8           3.8 -27.0  19.9     0.7
```

`return` counts all sales per unit spent. `next_return` is what one more unit
would bring, which is the number to compare when you move money. The last line
of the split adds everything up: moving money to TV may help a little, but the
range includes a loss. Two years of data can't say more.

`split(budget=200)` divides another amount, and `limit=0.2` keeps every channel
within 20% of its spend now. `result.curve("tv")` shows the sales to expect at
other levels of spend and `result.by_date()` splits each week into channels and
the rest.

## Add what an experiment found

Two years of sales say little about radio. A test by region does, because you
decide where the ads run. Plan one with
[`plan_region_test`](test-by-region.md), divide the added sales by the added
spend and pass the likely range.

```python
tested = effects.spend_effect(
    data, ["tv", "radio"], "sales", known={"radio": (0.3, 0.7)}
)
print(tested.channels()[columns].round(2).to_string(index=False))
```

```text
channel  return  return_low  return_high  next_return
     tv    1.88        0.89         3.55         0.90
  radio    0.52        0.32         0.71         0.32
```

## Models to compare

| Name | What it assumes |
| --- | --- |
| `curves` | An effect that arrives late and levels off. The default |
| `straight` | An effect that arrives late and never levels off |
| `plain_line` | Sales against spend, as in a simple chart |
| `no_effect` | Trend and seasons alone |

`result.leaderboard()` compares them on later periods they haven't seen.
`curves` gives the answer unless you choose with `models=["straight"]`, because
the others can't tell you when a channel is full. If `no_effect` predicts best,
the report says so.

## What to watch out for

- **Spend often follows demand.** If you advertise more before the holidays, or
  a search ad shows up because someone already wants to buy, returns look too
  high. Add what drives demand as `controls=["price", "holiday"]`. Only an
  experiment settles it.
- **Steady spend teaches nothing.** If a channel gets the same amount each week,
  its return can't be told apart from the usual sales. The `learned` column of
  `channels()` is near zero then.
- **No channel is assumed to hurt.** The range of a useless channel therefore
  stays a little above zero.
- **Two channels that always rise together** share their effect. Trust their sum
  more than each part.

We made up sales with known returns, 50 tables per line, and counted how often
the 90% range of a channel held its true return.

| Spend | Range held the truth |
| --- | --- |
| Varies by itself, 2 to 5 channels, weekly or daily | 91% to 96% |
| Rises and falls with the season | 90% |
| Works best at first, like a square root | 87% |
| Never levels off | 90% |
| Follows demand that isn't in the table | 18% |

In the last case returns came out 56% too high on average, and no check noticed.
This is why an experiment is worth its price.

## From the command line

```sh
falak-ml effect sales.csv --spend tv search --sales revenue
```

This finds the column with the dates, prints the report and saves the tables in
a new folder.
