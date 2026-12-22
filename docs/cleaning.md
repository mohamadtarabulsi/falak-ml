# Clean a messy file

Real files hold typed text, repeated rows, a missing decimal point or -999
where nobody knew the number. `clean_data` repairs the faults it is nearly
certain of, reports the rest and lists every change. Your own table stays as
it was.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(0)
days = pd.date_range("2025-01-01", periods=300)
week = np.sin(2 * np.pi * np.arange(300) / 7)
rows = []
for store, level in (("north", 120), ("south", 900)):
    sales = level * (1 + week / 5 + rng.normal(0, 0.05, 300))
    rows.append(pd.DataFrame({"Store": store, "Date": days, "Sales": sales}))
messy = pd.concat(rows, ignore_index=True)
messy["Date"] = messy["Date"].dt.strftime("%m/%d/%Y")
messy["Sales"] = messy["Sales"].map("${:,.2f}".format)
messy.loc[50, "Sales"] = "$13,215.00"  # The decimal point is missing.
messy.loc[70, "Sales"] = "-999"
messy.loc[80, "Sales"] = "closed"
messy.loc[400:402, "Sales"] = "$0.00"
messy = pd.concat([messy, messy.tail(1)]).drop(index=30)

clean = forecast.clean_data(
    messy, columns={"Store": "unique_id", "Date": "ds", "Sales": "y"}
)
print(clean)
```

```text
599 rows ready, 4 changed or removed, 1 to look at
  Read 01/31/2025 in ds as 2025-01-31.
  Fixed 1 x value about 100 times or more off the usual level
    north 2025-02-20: 13,215 blank
  Fixed 1 x code that stands for a missing value
    north 2025-03-12: -999 blank
  Fixed 1 x text in place of a number
    north 2025-03-22: closed blank
  Fixed 1 x row that repeats an earlier one
    south 2025-10-27: 726.81 removed
  Look at south: 3 zeros from 2025-04-11 on in a series hardly ever zero. Keep them if they mean closed. Blank them if they mean no data. Add "zeros" to fix to repair it.
  Longest run without a value: 1. Pass max_gap=1 to Predictor.
```

`clean.changes` holds the same facts as a table, with the row in your file,
the old value, the new value and the reason. A blank value counts as missing.
It is filled in while a model trains and is never scored.

```python
predictor = forecast.Predictor(
    horizon=7, freq=clean.freq, max_gap=clean.longest_gap
)
predictor.fit(clean.data)
print(predictor.predict().head())
```

## From the command line

```sh
falak-ml clean sales.csv
```

This prints what was repaired and saves `clean.csv`, `changes.csv` and
`to_look_at.csv` in a new folder. `falak-ml sales.csv` offers it, too.

## What it repairs

| Fault | What happens | Name in `fix` |
| --- | --- | --- |
| Numbers and dates stored as text, such as `$1,200.50` or `03/31/2025` | Read as numbers and dates | always |
| Midnights with a time zone, such as `2025-07-01T00:00:00-04:00`, without a column of release times | The local day | always |
| Text in place of a number, such as `closed` | Blank | always |
| A row that repeats an earlier one | Removed | `duplicates` |
| A code such as -999 in a series that never goes there | Blank | `codes` |
| A value about 100 times or more off the usual level | Blank | `typos` |
| Everything before some date in another unit, such as grams and then kilograms | Older values move to the latest unit | `units` |
| A last period that is still running | Removed | `unfinished` |
| Zeros in a series that is hardly ever zero | Reported | `zeros` |
| One value repeated far longer than usual | Reported | `stuck` |
| A long run of zeros in a series that sells nearly every time | Reported | `stockouts` |
| One value more than 4 times larger than any other of its series | Reported | |
| Two series with the same latest 50 values | Reported | |
| Values dated in the future | Reported | |
| A code such as -999 in another column | Reported | |

Zeros and repeated values are only reported because they are often right. A
closed shop sells nothing, and a price can stay the same for months. If you
know that they mean missing data, pass `fix=("auto", "zeros")` or
`fix="all"`. `fix="none"` reports everything and repairs nothing.

If the file has a column with the units left, pass its name as `stock=`. Then a
zero on an empty shelf no longer counts as a day without demand. See
[out of stock](out-of-stock.md).

A model may still react to a real jump, such as a store that doubles its
sales. `clean_data` leaves those alone.

## Turn orders into daily or weekly totals

Several rows for the same series and date stop with an error, because only you
know whether to add them up. Use `combine="sum"` for sales and orders, or
`"mean"`, `"last"`, `"first"`, `"min"` or `"max"`. In such a list, equal rows
count as separate sales. They are removed as copies only if another column, such
as an order ID, is different in nearly every row.

```python
orders = pd.DataFrame(
    {
        "ds": pd.Timestamp("2025-01-01")
        + pd.to_timedelta(np.sort(rng.uniform(0, 200, 900)), unit="D"),
        "y": rng.integers(1, 9, 900),
    }
)
weekly = forecast.clean_data(orders, combine="sum", freq="W-SUN", empty=0)
print(weekly)
```

`empty=0` writes a zero for a period without any order. Without it the period
counts as missing. So do the last few periods of a store that has orders nearly
every time and ends before the others, as its report is probably late. When adding up,
a first or last period that the file only covers in part is left out.

In a period with such a zero, other columns repeat the value before it, as for a
price. A column that marks some days only, such as `yes` for a promotion, stays
blank there, which means no.

A week is named by its last day, here Sunday, and `W-SAT` ends it on Saturday.
`MS` names a month by its first day and `ME` by its last. The printed report
says so if each date is a last day.

## Does it use the future?

A value is judged by the rows before it and at most three rows after it, so
scores on past dates stay honest. Three steps do look at the whole file. The
first rows of a series, 18 for monthly data, are judged together. A series with
many suspected typos keeps them, because so many are unlikely to be mistakes. A change of unit is applied to all older rows.
Reports that change nothing, such as the one on a single large value, may use
every row.

## How well does it work?

We planted faults in 200 monthly series of the public M4 competition,
trained on 150 months and forecast the next 18. The table shows the error of
`four_theta`, where 1 is the usual error of repeating last year.

| Planted fault | As is | Cleaned |
| --- | --- | --- |
| None | 0.985 | 0.985 |
| One value 100 to 10,000 times too high in a tenth of the series | 84.7 | 0.985 |
| Three values 100 times too high in every series | 57.7 | 1.135 |
| Three values of -999 in every series | 2.22 | 0.979 |
| Older values 1,000 times too high in every series | 935 | 5.45 |

A few unit changes in every hundred were too unclear to repair, which
explains the last row. They are reported as a jump to check. Without planted
faults, cleaning changed at most 3 in 1,000 series of the M4 frequencies we
tried.

The idea of judging a point by how far it lies from its recent neighbors
follows the [Hampel filter](https://doi.org/10.1080/01621459.1974.10482962).
See [how the check works](algorithms.md#when-is-a-value-a-typing-mistake).
