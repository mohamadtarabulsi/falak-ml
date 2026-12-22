# Decide everything yourself

`auto` makes every choice for you. `advanced` makes none. Use it when you know
the data and want each choice written down, or to repeat a run of
[`auto`](auto.md) with your own edits. Install `falak-ml[forecast]` first.

## See what must be set

This makes 120 days of sales. A promotion is known a week ahead. The column
`Tomorrow` holds the sales of the next day, which nobody can know in time.

```python
import warnings

import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(0)
promo = (np.arange(127) % 5 == 0).astype(int)
sales = pd.DataFrame({
    "Date": pd.date_range("2026-01-01", periods=127),
    "Sales": 100 + 40 * promo + rng.normal(0, 5, 127).round(),
    "Promotion": promo,
})
sales["Tomorrow"] = sales["Sales"].shift(-1)
sales.loc[120:, "Sales"] = np.nan
sales.loc[119:, "Tomorrow"] = np.nan

try:
    forecast.advanced(sales, {"horizon": 7, "date": "Date"})
except ValueError as error:
    print(error)
```

```text
Nothing is decided for you here. Still open:
  target: Column to forecast, several columns with one series each, or 'rows' for the number of rows
  series: Columns that name a series, or an empty list for a single one
  freq: Calendar, such as D, W-SUN, MS or h
  combine: How to turn several rows of a period into one, such as sum or mean
  empty: Target for a period without rows, such as 0 for a list of sales, or null
  stock: Column with the units left at the end of each period, or null
  fix: Repairs of clean_data to apply
  known: Number columns filled in for future dates
  past: Number columns known only up to today
  static: Number columns that never change in a series
  categorical: Text columns that never change in a series
  flags: Text columns turned into one 0 or 1 column for each listed word. With an empty word, a blank counts as no
  max_gap: Most missing periods in a row to fill in training
  cut_gaps: Whether to use only the rows after a longer gap, or else stop, and those since a new weekday has values
  keep_ended: Whether to learn from series that stopped, or else leave them out
  skip_closed: Whether to leave out weekdays and hours at which a series usually has no value
  min_history: Rows that a series needs to join training
  metric: Error that ranks the models
  season: Rows per season, such as 7 for daily data
  preset: Set of models to compare, or null
  models: Names of more models to compare
  weights: Your own mix of the models, or empty for the best one on past dates
  windows: Past dates on which the models are compared
  calibration_windows: Past dates that set the ranges
  level: Share of outcomes that a range should hold
  lowest: Smallest value the target can take, or null
  time_limit: Seconds for comparing models, or null
  trust: Trust report: quick, full or none
```

Every line is a setting that is still open. A misspelled name or a value of the
wrong type stops the run too, and the message names the setting.

## Set it all

```python
settings = {
    "horizon": 7, "date": "Date", "target": "Sales", "series": [],
    "freq": "D", "combine": None, "empty": None, "stock": None,
    "fix": [],
    "known": ["Promotion"], "past": [], "static": [], "categorical": [],
    "flags": {}, "max_gap": 0, "cut_gaps": False, "keep_ended": False,
    "skip_closed": True, "min_history": 0, "metric": "mae", "season": 7,
    "preset": None, "models": ["seasonal", "ridge"], "weights": {},
    "windows": 4, "calibration_windows": 4, "level": 0.8, "lowest": 0.0,
    "time_limit": None, "trust": "none",
}
result = forecast.advanced(sales, settings)
print(result.forecast.round(1).to_string(index=False))
```

```text
      Date  forecast   low  high
2026-05-01     139.3 125.7 151.9
2026-05-02     100.9  87.6 113.2
2026-05-03     101.0  90.8 110.5
2026-05-04      99.5  89.5 108.8
2026-05-05     100.4  91.9 108.2
2026-05-06     137.2 125.9 147.7
2026-05-07      99.7  85.1 113.3
```

`models` takes any name from the [model catalog](forecast-catalog.md), and
`preset` adds a whole [set of models](predictor-quality.md). `weights` fixes
your own mix, such as `{"ridge": 0.7, "seasonal": 0.3}`.

`skip_closed` is for shops that close on some weekdays or at night. If a series
had almost no value on Sundays in its last 12 weeks, its Sundays get no forecast,
and the report says so. Set it to `False` to forecast every date. As there is
nothing to learn from, a closed day then gets about the value of the last open
day.

## Leaks still raise a warning

A leak is an input that gives the answer away. The past looks perfect with it,
and real forecasts fail. `advanced` keeps the input, since you asked for it,
and warns you:

```python
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    forecast.advanced(sales, settings, past=["Tomorrow"])
for text in dict.fromkeys(
    str(w.message) for w in caught
    if issubclass(w.category, forecast.LeakageWarning)
):
    print(text)
```

```text
'Tomorrow' almost repeats the target 1 period later in 1 of 1 series checked, before that target was released. Remove it, or correct the time when it became known. Accuracy on past dates may not hold for new forecasts.
```

Leave such a column out, or [record when each value became known](forecast-exogenous.md).
Set `trust` to `"quick"` or `"full"` for a [trust report](trust-report.md)
that also checks for luck and for ranges that miss too often.

## Edit the settings file

`result.settings.save("mine.json")` writes one line per setting. Change what
you like in a text editor and pass the file back. Words after the file replace
single settings for one run:

```python
result.settings.save("mine.json")
wide = forecast.advanced(sales, "mine.json", level=0.95)
width = (wide.forecast["high"] - wide.forecast["low"]).mean()
print(width > (result.forecast["high"] - result.forecast["low"]).mean())
```

```text
True
```

`horizon="4 weeks"` makes the same forecast for a longer time. The past dates to
test on are then chosen again, as a longer horizon leaves room for fewer. For
another calendar, start again with `auto` and `change={"freq": "weekly"}`.

The file works in a terminal too, and the results go to a new folder. For this
table, first run `sales.to_csv("sales.csv", index=False)` in Python:

```sh
falak-ml advanced sales.csv mine.json --set level=0.95 --output wide
```
