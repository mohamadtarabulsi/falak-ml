# Let it try every column

You don't have to know which column to predict. Falak ML tries them all, trains
the three likeliest ones fully and shows every answer.

```sh
falak-ml churn.csv
```

It asks nothing. A table with one row per customer, order or machine gives a
report like this one:

```text
left: right in 75% of rows, a simple guess (no) in 66%.
  Filled in 60 blank cells: left/predictions.csv
plan: right in 98% of rows, a simple guess (basic) in 47%.
  Check first: bill does nearly all of the work. Leave it out if you don't know it yet when you predict plan (log loss 0.9944 without it, 0.03778 with it, with quick models).
bill: off by 1.61 on average, a simple guess (19.6) by 7.1.
  Check first: plan does nearly all of the work. Leave it out if you don't know it yet when you predict bill (RMSE 8.995 without it, 1.975 with it, with quick models).

Every other column, after a quick look:
  calls: off by 0.979 on average, a simple guess by 1.26
  tenure: off by 14.1 on average, a simple guess by 14.8

Left out as answers:
  customer_id counts the rows
```

Each score comes from rows that the model never saw. The simple guess always
says the most common word or the middle number. If a model is no better than
that, the report says so.

This needs version 0.9.0 or later. `falak-ml explore churn.csv` does the same
without looking for other questions first.

## How it works

1. A small forest of trees learns each column from the others, on up to 2,000
   rows. That takes about a second for most files.
2. The three likeliest columns are trained fully. Each one gets models of its
   own kind, as a yes or no needs others than a price.
3. Columns that are only filled in after the answer is known are left out, and
   the report names them.
4. The report shows every answer, and each trained column gets its own folder
   with the model, the scores and the reasons.

The best guess by name comes first, such as `churned` or `price`. The next two
also count by how well the quick model predicted them. Row numbers, copies of
another column and columns that nothing explains come last.

No program can tell from a table alone what you want to know. On 70 public
tables whose owners name the column they meant, that column was one of the three
in 51. The quick look also covers the others, so 68 of the 70 reports hold a
score for it. In the last two it couldn't be learned. On 159 more tables, where
a language model named the column from the owner's text, it was one of the three
in 107. The names alone gave 95 there, and 50 of the first 70.

So [say what you want to know](your-words.md) if you can, or name the columns to
train fully:

```sh
falak-ml churn.csv "how long do they stay?"
falak-ml explore churn.csv --columns tenure calls
```

Both need version 0.10.0 or later. Before it, `falak-ml table churn.csv --target
tenure` trains one column.

## Set a time limit

Everything takes at most five minutes. More time lets slower models take part:

```sh
falak-ml churn.csv --minutes 30
```

On a table with 31,000 rows, three minutes instead of one brought the average
error of a price from 7.07 down to 4.62. A simple guess was off by 138.

On a file with hundreds of thousands of rows, a model learns from as many of
them as the time allows, picked at random. The report says how many, and more
minutes mean more rows.

`falak-ml explore` also takes `--full 5` to train five columns, and
`--quality fast` for fewer models.

## Luck

The best of many columns looks better than a guess by luck more often than a
single one. So the gain has to be larger the more columns were tried: 1.6
standard errors for one column, 2.5 for eight and 3.1 for fifty. Below that, the
report says "Don't rely on it yet". More rows usually settle it.

We tried this on 32 made-up tables with 200 rows. In 16 of them nothing followed
from anything: 13 of 48 columns passed the test for a single column, and 3 the
stricter one. In the others, 30 columns with a real link passed the first test
and 25 the second.

## What the folder holds

| File | What it holds |
| --- | --- |
| `report.txt` | Every answer in words |
| `answers.csv` | A row per column: how it was trained, its error and that of the simple guess |
| `decisions.csv` | Which columns were chosen, and why |
| `left/`, `plan/`, `bill/` | A folder per trained column, as from [`falak-ml table`](tables.md) |

If the column has blank cells, `predictions.csv` in its folder fills them in.
`falak-ml churn-answers/left/model.falak` [predicts new rows](saved-models.md).

## In Python

`try_columns` is the quick look alone. It returns a row per column:

```python
import numpy as np
import pandas as pd

from falak_ml import tables

rng = np.random.default_rng(0)
size = rng.uniform(20, 120, 400).round()
flats = pd.DataFrame(
    {
        "flat": np.arange(400),
        "size": size,
        "mood": rng.normal(size=400),
        "rent": 10 * size + rng.normal(0, 40, 400),
    }
)
print(tables.try_columns(flats).round(2).to_string(index=False))
```

```text
column   kind  error  simple_guess  better            note
  flat           NaN           NaN     NaN counts the rows
  size number   3.38         25.46    0.87                
  mood number   0.81          0.80   -0.01                
  rent number  30.76        253.49    0.88
```

`better` is the share of the error of a simple guess that the model avoids. The
size follows from the rent, and the mood from nothing.
