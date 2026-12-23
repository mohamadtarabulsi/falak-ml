# Forecast a spreadsheet with one command

Use `auto` when you have a table with dates and numbers and want a tested
forecast without choosing anything. It finds the columns, repairs the rows,
compares models on past dates, mixes the best and explains the result.

## Install it

New to Python? [Follow the steps for Windows, macOS or Linux](install.md). If you
already use Python 3.11 to 3.15, type this in a terminal:

```sh
python -m pip install "falak-ml[forecast,excel]"
```

## Get a table

One row per day, week or month is enough. The first row holds the column names,
which are free. Leave out titles above it and totals below the dates. If you
know something ahead, such as a promotion, add rows for the coming dates and
leave the column to forecast blank there. If only the days with a promotion are
marked, a blank counts as no, and the report says so. `Yes` and `yes` are one
word. The report names a word for the coming dates that the past never had, as
nothing can be learned about it. To practice, run this in Python. It writes
`sales.csv` with made-up sales of two stores and two faulty entries of -999.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
days = pd.date_range("2026-01-01", periods=187)
tables = []
for store, size in {"Airport": 80, "Downtown": 200}.items():
    promo = rng.random(len(days)) < 0.15
    level = size * (1 + 0.3 * (days.day_of_week >= 5) + 0.4 * promo)
    sales = (level + rng.normal(0, size / 15, len(days))).round()
    tables.append(pd.DataFrame({
        "Date": days,
        "Store": store,
        "Sales": np.where(days < "2026-06-30", sales, np.nan),
        "Promotion": np.where(promo, "yes", "no"),
    }))
table = pd.concat(tables)
table.loc[table["Date"] == "2026-03-10", "Sales"] = -999
table.to_csv("sales.csv", index=False)
```

## Run it

```sh
falak-ml auto sales.csv --horizon "1 week"
```

The horizon is how far ahead to look: a time, or a number of rows such as `7`.
It counts from the last date with a value. After a table that ends with a month,
`"1 month"` covers the whole next month.
While it runs, it names each model it has tested and how long that took.
[`falak-ml can-predict`](can-it-be-predicted.md) estimates the time beforehand.
After less than a minute for this file, it prints:

```text
Sales, 2026-06-30 to 2026-07-06, 2 series
=========================================
On 13 past dates the same models missed by 7.626 on average, or 5% of the usual
size. That is 59% less than repeating last week.

What was done
- Dates: Date (holds dates)
- Forecast column: Sales (is the only column of numbers)
- One forecast for each: Store (separates rows of the same date)
- Inputs known ahead: Promotion (filled in for every future date)
- Models used: ridge (linear) 60%, extra_trees (decision trees) 40%
- Fixed 2 x code that stands for a missing value

Next: sales-forecast/forecast.csv holds the forecast. To change a choice, edit
sales-forecast/settings.json and pass it to advanced.
```

## Read the report

- **The first lines** say how far off the forecast usually is. It was tested on
  past dates, with only what was known then. "Repeating last week" means copying
  its values, and for monthly rows it is last year. If the forecast is not
  better than that, use the copy. If the average of the past does about as
  well, the report says so. The table then holds little that a model can learn.
- **What was done** gives each choice and its reason. Check that the date, the
  column to forecast and the series are what you meant.
- **Left out** lists columns that did not help or that gave the answer away, and
  weekdays and hours at which a store is closed. `--set skip_closed=false` keeps
  those, with about the value of the last open day. If a store began to open on
  another weekday some weeks ago, the rows from before are left out too.
- **Please check** lists doubtful or missing values, stores that end before the
  others and failed checks. Look at these first. This list and the one above
  appear only when needed. If a missing row means that nothing was sold, add
  `--set empty=0`. Otherwise the forecast is the usual amount of a day with a
  sale, which is too high.

## Open the folder

| File in `sales-forecast` | What it holds |
| --- | --- |
| `forecast.csv` | One row per store and day: `forecast`, `low` and `high` |
| `report.txt` | The report above and the [trust report](trust-report.md) |
| `changes.csv` | Every repaired value, before and after |
| `settings.json` | Every choice, ready to edit |
| `decisions.csv` | Every choice with who made it and why |
| `model.falak` | The trained models, for [`Predictor.load`](predictor.md) |

About 8 of 10 real values should land between `low` and `high`. An existing
folder is never replaced. Pass a new name with `--output`.

On a short history the range can rest on a single past date. The report then
says so, and how many errors that date gave. If something unusual hits all
series at once, fewer values land inside. A very short history gets a range
only with 50 series or more. With fewer, `low` and `high` stay blank.

## Do the same from Python

```python
from falak_ml import forecast

result = forecast.auto("sales.csv", "1 week")
print(result.forecast.head(3).round(1).to_string(index=False))
```

```text
  Store       Date  forecast   low  high
Airport 2026-06-30      80.2  75.4  84.6
Airport 2026-07-01      82.3  74.7  89.2
Airport 2026-07-02     112.9 103.7 121.4
```

`print(result)` shows the report, `result.choices` lists every setting with its
reason, and `result.save("my-forecast")` writes the folder. Pass
`progress=False` to hide the messages about the running step, or a function
to receive them.

## Change one choice

If a column was read wrongly, name it with `--target`, `--date` or `--series`.
`--target rows` forecasts how many rows each period has, such as visits or
support tickets. That is also the default if no column holds amounts.
Replace any other setting with `--set`, for example for wider ranges:

```sh
falak-ml auto sales.csv --horizon "1 week" --set level=0.95 --output wide
```

In Python, pass `change={"level": 0.95}`. `--set freq=weekly` turns daily rows
into one value per week, and `freq=monthly` into one per month. `--quality fast`
takes less time and `--quality best` looks longer. If the `chronos` extra is
installed, `auto` downloads a pretrained model. `--no-pretrained`
(`pretrained=False` in Python) leaves it out.

With 40,000 rows or more and PyTorch installed, `auto` also trains a new [neural
network](neural.md) and keeps it only if it improves the mix on past dates.
`--set models=[]` leaves it out and saves a third to half of the time.

## Run saved settings again

When new rows arrive, repeat the run without choosing again. A horizon such as
`"1 month"` then counts from the new last date. If the run uses an input known
ahead, such as a promotion, first fill in the coming dates:

```sh
falak-ml advanced sales.csv sales-forecast/settings.json --output july
```

```python
result.settings.save("settings.json")
again = forecast.advanced("sales.csv", "settings.json")
print(again.forecast.equals(result.forecast))
```

```text
True
```

[Decide everything yourself](advanced.md) explains each setting.
