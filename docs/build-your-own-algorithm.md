# Build your own recommendation algorithm

Use this when you want to decide what goes on a list, in what order and why.
An algorithm has four steps, and you can replace each one:

1. **Candidates** collect items worth a look.
2. **Filters** leave some out and record the reason.
3. A **score** orders the rest: the chance of each action times what that
   action is worth to you.
4. **Rules** arrange the final list, such as at most three items per brand.

## Try it

```python
import numpy as np
import pandas as pd

from falak_ml import recommend

rng = np.random.default_rng(0)
count = 20_000
customer = rng.integers(0, 1_000, count)
# Each customer prefers one of five brands. Many hide the items of brand E.
own = customer % 5 + 5 * rng.integers(0, 20, count)
item = np.where(rng.random(count) < 0.7, own, rng.integers(0, 100, count))
hidden = (item % 5 == 4) & (rng.random(count) < 0.3)
action = rng.choice(["view", "buy"], count, p=[0.8, 0.2])
events = pd.DataFrame(
    {
        "customer": customer,
        "item": item,
        "time": pd.date_range("2026-01-01", periods=count, freq="5min"),
        "action": np.where(hidden, "hide", action),
    }
)
items = pd.DataFrame(
    {
        "item": range(100),
        "brand": ["ABCDE"[number % 5] for number in range(100)],
        "price": rng.integers(5, 60, 100),
        "stock": rng.integers(0, 12, 100),
    }
)

mine = recommend.Pipeline(
    candidates=["alike", "popular-lately"],
    filters=[recommend.Bought(), recommend.InStock("stock")],
    score={"buy": 10, "view": 1, "hide": -20},
    rules=[recommend.Limit("brand", 3)],
)
mine.fit(events, items=items)
print(mine.recommend(7, count=4).round(3).to_string(index=False))
```

This prints:

```text
 customer  rank  item  score                             reason
        7     1    47  0.280 People who chose 2 also chose this
        7     2    12  0.192 People who chose 2 also chose this
        7     3    82  0.190 People who chose 2 also chose this
        7     4    74  0.054                     Popular lately
```

## See why an item is on the list, or isn't

```python
story = mine.explain(7, count=4).round(3)
columns = ["rank", "item", "chance of buy", "score", "note"]
print(story[columns].iloc[[0, 1, 2, 3, 4, 5, -2, -1]].to_string(index=False))
```

```text
 rank  item  chance of buy  score                          note
    1    47          0.022  0.280
    2    12          0.015  0.192
    3    82          0.013  0.190
    4    74          0.006  0.054
 <NA>    97          0.013  0.184 left out: at most 3 per brand
 <NA>    57          0.012  0.177 left out: at most 3 per brand
 <NA>     1            NaN    NaN        left out: out of stock
 <NA>     3            NaN    NaN        left out: out of stock
```

A chance is about customers who come back, during a period as long as the
latest tenth of the events. The order of the chances is what we tested. Their
size can be off: on five public tables they were 13 to 24% too low four times
and four times too high once. `suggested_by` names the candidates that found the
item.

## Test it before you use it

`fit` doesn't test anything. `compare` tests algorithms on later events that
none of them has seen. The name `"default"` stands for what `Recommender` would
choose, and any name from `recommend.models()` works too.

```python
result = recommend.compare(
    {"mine": mine}, "default", events=events, items=items
)
board = result.leaderboard()
print(board[["model", "ndcg", "hit_rate", "variety"]].round(3).to_string(index=False))
```

```text
  model  ndcg  hit_rate  variety
default 0.195     0.482    0.883
   mine 0.115     0.227    0.760
popular 0.042     0.125    0.059
```

Here the limit per brand costs a lot, because each customer wants one brand.
The result is a `Recommender` that uses the best algorithm. To use yours anyway,
keep `mine`.

## Pieces to choose from

| Step | Pieces |
| --- | --- |
| `candidates` | Any single method from `recommend.models()`, a list of items, `Favorites("brand")` for items of a customer's favorite brands, `Newest("released")` for new items |
| `filters` | `Bought()`, `Seen()`, `Disliked()` or `Disliked("author")`, `InStock("stock")`, `Fresh("released", days=30)` |
| `score` | The worth of each action, a function, or `"order"` to keep the order of the candidates |
| `rules` | `Limit("brand", 2)`, `Variety("brand", fade=0.7)`, which lowers the score of each further item of a brand, and `Pin("sku-1", place=2)` |

Rules run in the order you list them. Short lists are filled with popular items
unless you pass `fill=False`.

## Use your own code

Every step accepts a function. A function for candidates gets the known events,
the customers and the number of items wanted. The other steps get a table with
the customer, the item and all columns of your item table.

```python
def latest_again(known, customers, count):
    """Shows what each customer looked at last."""
    rows = known[known["customer"].isin(customers)]
    return rows.iloc[::-1].groupby("customer").head(count)


def affordable(table):
    return table["price"] < 30


own_code = recommend.Pipeline(
    candidates={"latest": latest_again, "alike": "alike"},
    filters=[recommend.Bought(), affordable],
    score=lambda table: -table["price"],
    fill=False,
).fit(events, items=items)
print(own_code.recommend(7, count=3).to_string(index=False))
```

```text
 customer  rank  item  score                              reason
        7     1    55   -5.0 People who chose 12 also chose this
        7     2    87   -6.0  People who chose 2 also chose this
        7     3    49   -7.0 People who chose 24 also chose this
```

A model with `fit(events)` and `recommend(customers, count)` can also be a
candidate.

## What to watch out for

- `InStock` looks at today's stock, so tests on past events skip it.
- Your functions must use only the events they get. Falak warns when one names
  items from the future or finds nearly every later choice.
- Item columns such as total sales leak if they were counted after the test
  began. Falak warns about those that follow later sales too closely.
- With a negative worth, such as `"hide": -20`, the score can fall below zero.
  Such items stay on the list if nothing better is left.
- Three ideas come from X's published algorithm (xai-org/x-algorithm,
  Apache-2.0): one chance per action times its worth, a decay for repeated
  authors, and filters with reasons. No code was copied.
