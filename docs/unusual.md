# Find days and rows that are far from usual

A typo, a broken sensor or a closed shop can hide in a long table. This looks
at all of them in one go.

```sh
falak-ml unusual sales.csv
falak-ml unusual customers.csv --rows
```

The first line compares days. The second compares rows, such as customers.

## Days

Each value is compared with the same weekday, hour or month around it. This
example plants two mistakes in sales that otherwise only follow the week.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(0)
days = pd.date_range("2026-01-05", periods=200)
usual = np.where(days.day_of_week >= 5, 60, 30)
data = pd.DataFrame({"date": days, "sales": rng.poisson(usual)})
data.loc[50, "sales"] = 300  # One zero too many.
data.loc[120, "sales"] = 0  # The shop was closed.

found = forecast.unusual_dates(data)
print(found.report())
```

```text
2 of 200 values of sales are far from the days around them.
- 2026-02-24: 300, usually about 33
- 2026-05-05: 0, usually about 31
A real event, such as a promotion, is unusual too. Look before you correct anything.
```

`found.table` holds every unusual value with what would have been usual.
`distance` counts typical errors, and `distance=4.5` is the limit. A smaller
limit finds more mistakes and raises more false alarms.

We planted 30 mistakes in a table of 40 shops and 300 days, half of them zeros
and half of them 2.2 times too high. It found 27 of them, with 2 false alarms
in 12,000 values.

## Rows

A table without dates has no usual day, so each row is compared with all
others. Rows with an impossible number or a name that hardly occurs come first.
Then come rare mixes of ordinary values.

```python
from falak_ml import tables

customers = pd.DataFrame(
    {
        "age": rng.integers(20, 70, 500),
        "region": rng.choice(["north", "south"], 500),
    }
)
customers.loc[7, "age"] = 430
customers.loc[9, "region"] = "nrth"
print(tables.unusual_rows(customers, count=2).report())
```

```text
The 2 of 500 rows least like the others. Every table has some, so this alone doesn't mean that something is wrong.
- row 8: age is 430, region is north
- row 10: region is nrth, age is 64
```

Rows count from 1, without the line of names. IDs are left out, since they are
different in every row anyway.

## Which guide do you need?

| You want to | Read |
| --- | --- |
| Check one table now | This guide |
| Repair the mistakes | [Cleaning](cleaning.md) |
| Compare new values with a forecast | [Anomalies](anomalies.md) |
| Watch values as they arrive | [Monitor](monitor.md) |
