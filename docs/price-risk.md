# Measure how much a price can lose

Nobody can tell if a price rises tomorrow. How far it may move can be told much
better, because rough days follow rough days. This says how rough a price is now,
how much it loses on bad days, and how often that was right before.

```sh
falak-ml price-risk prices.csv
```

The file needs a date and a price per row, and a name if it holds several prices.
It works for shares, funds, coins, futures and the value of an account. Open, high
and low make it more exact. Bars within days become days if there are enough.

## In Python

```python
import numpy as np
import pandas as pd

from falak_ml import markets

rng = np.random.default_rng(3)
rough, moves = 0.012**2, []
for shock in rng.standard_t(5, 1500) * 0.6**0.5:
    moves.append(shock * rough**0.5)
    news = 0.05 + 0.1 * (moves[-1] < 0)
    rough = 0.05 * 0.012**2 + news * moves[-1] ** 2 + 0.85 * rough

days = pd.bdate_range("2021-01-04", periods=1500)
prices = pd.DataFrame({"date": days, "close": 100 * np.exp(np.cumsum(moves))})
found = markets.price_risk(prices)
print(found.report())
```

```text
The price is 44.44 on 2026-10-02, after 1,500 days.
- It moves about 1.2% per day now, or 19% per year. That is rougher than on 62% of its past.

How much could be lost:
- After 1 day: more than 1.8% one time in 20, and more than 3.0% one time in 100, then 3.9% on average.
- After 5 days: more than 4.3% one time in 20, and more than 7.1% one time in 100, then 9.3% on average.
- After 20 days: more than 8.7% one time in 20, and more than 14.1% one time in 100, then 18.8% on average.
- Chance to close at some point within 20 days: 5% lower 25.0%, 10% lower 5.5%, 20% lower 0.4%.

Was it right before? In the last 1,000 days, each judged only by those before it:
- 60 went past the one in 20 line, 50 due, and 10 went past the one in 100 line, 10 due. That fits.

The past:
- The deepest fall was 67%, from 2023-03-06 to 2026-08-28. It hasn't come back since.
- Now it is 65% below its highest.

What this rests on:
- How rough a day will be, judged by: rough days follow rough days. That was the most exact way on days it hadn't seen.
- It doesn't say if the price rises or falls. A price can also do what it never did before.
```

To ask about one price instead, such as 100,000 for a coin, use the [chance to
end above a level](level-chance.md).

`found.ahead` has the losses, `found.history` each day with its lines, and
`found.falls` the ten deepest falls. `found.phases` lists its calm and rough
phases. Give `ahead` other numbers of days to look further.

## How it works

1. Four ways to judge how rough a day will be compete on the last 1,000 days: every
   day alike, a mean that favors recent moves, and a model in which rough days
   follow rough days and falls count more ([Glosten, Jagannathan and Runkle
   1993](https://doi.org/10.1111/j.1540-6261.1993.tb05128.x)), with and without
   highs and lows. Each day is judged only by the days before it.
2. The best way plays out the coming days 20,000 times with shocks of the past.
   Beyond the 5% largest, a curve for rare events draws them, so days can be worse
   than any so far ([McNeil and Frey
   2000](https://doi.org/10.1016/S0927-5398(00)00012-8)).
3. Two hidden states, calm and rough, split its past into phases ([Hamilton
   1989](https://doi.org/10.2307/1912559)). They are named only if they fit much
   better than one kind of day. When a phase began is known only afterwards, and
   the last one can still change.
4. It counts how many losses went past the lines before. Too many or too few are
   named in the report.

On the last 1,000 days of the S&P 500, the Nasdaq and the price of oil until 2018,
losses went past the one in 100 line 12, 11 and 11 times, with 10 due. The lines
were 7% to 12% more exact than the usual way, which takes them from the past year.

## Limits

- It assumes no rise and no fall on average, because the past one is no forecast.
- "Lose" means the price itself, without fees, borrowed money or a stop.
- The chance to close lower at some point looks at the end of each day, not at the
  lowest price within it.
- Each price stands alone. Several of them can fall on the same day.
- Something new, such as a coin that is hacked, isn't in the past of its price.
