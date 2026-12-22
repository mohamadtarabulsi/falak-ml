# Tell an empty shelf from a day without demand

A shop that has no bread sells no bread. The sales file shows 0, but customers
still wanted some. A model that learns from such zeros forecasts too little,
the next order is too small, and the shelf is empty again.

`clean_data` repairs this if the file has a column with the units left at the
end of each day. A yes and no column that says whether the item was in stock
works too.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(0)
days = pd.date_range("2025-01-01", periods=210)
rows = []
for item in ("bread", "milk", "tea"):
    demand = rng.poisson(20 + 8 * np.sin(2 * np.pi * np.arange(210) / 7))
    stock = 0
    for day, wanted in zip(days, demand):
        if day.day_of_year % 4 == 0:
            stock = 80
        sold = min(wanted, stock)
        stock -= sold
        rows.append((item, day, sold, stock, wanted))
sales = pd.DataFrame(
    rows, columns=["unique_id", "ds", "y", "on_hand", "demand"]
)

clean = forecast.clean_data(sales, stock="on_hand")
print(clean.changes["action"].value_counts())
out = sales["on_hand"] == 0
short = out & (sales["y"] > 0)
print(sales.loc[short, ["y", "demand"]].mean().round(1).to_dict())
print(round(clean.data.loc[short, "y"].mean(), 1))

average = pd.DataFrame(
    {
        "recorded": sales["y"],
        "cleaned": clean.data["y"],
        "wanted": sales["demand"],
    }
).mean()
print(average.round(1).to_dict())
```

```text
action
raised    76
blank     29
Name: count, dtype: int64
{'y': 15.6, 'demand': 24.7}
25.3
{'recorded': 18.3, 'cleaned': 20.4, 'wanted': 20.3}
```

The example knows what customers wanted. On days that sold out, the file shows
15.6 units and customers wanted 24.7. The cleaned value is 25.3. Over all days
the average rises from 18.3 to 20.4, and the truth is 20.3.

[Automatic mode](auto.md) does this by itself if a column named like `On hand`,
`Stock` or `In stock` shows days with nothing left. Its report says so, and
`--set stock=null` turns it off.

## What changes

| Day | What happens |
|---|---|
| Nothing left and nothing sold | The value becomes blank, because demand is unknown |
| Nothing left after some sales | The sale is raised to the demand to expect on such a day |
| Something left | Nothing, also if the sale is 0 |
| Stock unknown | Nothing |

`clean.changes` lists every change with the row, the old and the new value. The
raised value never uses later days. It is the average demand of a day that
wants at least what was sold, given the last days of the same weekday.

A period that adds up several rows takes the lowest stock among them.

Fit with `Predictor(..., max_gap=clean.longest_gap)`, so that the blank days
are accepted. See [calendar gaps](calendar-gaps.md).

## Does it help?

This simulation knows the true demand: 100 items, 250 days, four random seeds,
and orders that are often too small. The forecast is the average per weekday of
the last eight weeks. The table shows the error of the next 14 days against the
expected demand.

| Sales used | Bias, usual items | Error | Bias, slow items | Error | Bias, fast items | Error |
|---|---|---|---|---|---|---|
| As recorded | -11.2% | 21.7% | -14.8% | 29.5% | -10.3% | 15.2% |
| All sold-out days blank | -6.0% | 18.8% | -12.6% | 28.2% | -3.1% | 9.2% |
| Only empty days blank | -6.5% | 18.7% | -7.9% | 25.7% | -6.6% | 11.7% |
| `clean_data(stock=...)` | -1.5% | 17.2% | -2.0% | 25.5% | -2.6% | 8.5% |
| True demand (not available) | -1.1% | 16.4% | -1.2% | 24.1% | -2.1% | 8.1% |

Blanking every sold-out day is worse, because those are the busy days.

## Without a stock column

`clean_data` then only reports runs of zeros that chance hardly explains.
Nothing changes unless you ask for it with `fix=("auto", "stockouts")`. Items
that sell rarely are left alone, since a week without a sale is normal there.

## Watch out

- An item that sells out on the same weekday every week has no full day to
  learn that weekday from. The estimate then uses the other weekdays and can be
  too high or too low.
- A sold-out day early in the history stays as recorded, until at least four
  days that did not sell out are known.
- A stock column that reads zero on most days with sales is ignored and
  reported.
- Customers may have bought something else instead. The cleaned value is what
  they wanted of this item, not what the shop lost.
