# Catch inputs that already contain the answer

A column filled in after the fact can hold the value you want to predict. Past
accuracy then looks excellent, and new forecasts fail because the column isn't
filled in yet. `Predictor`, `run` and `backtest` look for this every time.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = pd.date_range("2025-01-01", periods=120)
rng = np.random.default_rng(3)
sales = pd.DataFrame({
    "ds": days,
    "temp": rng.normal(20, 5, size=120),
    "known_at": days - pd.Timedelta(30, "D"),
})
sales["y"] = 80 + 2 * sales["temp"] + rng.normal(scale=4, size=120)
sales["staff_hours"] = sales["y"] / 10 + rng.normal(scale=0.05, size=120)

predictor = forecast.Predictor(7, known=["temp", "staff_hours"])
print(predictor.check_inputs(sales).round(3).to_string(index=False))
```

```text
      input   match  periods_ahead  series  checked  unexplained
staff_hours repeats              0       1        1        0.046
```

`staff_hours` moves with sales on the same date in the only series checked. It
leaves 5% of the usual surprise in sales unexplained, yet the data says it was
known 30 days earlier. Training on it issues a `LeakageWarning` that names the
column. Temperature also drives sales here and passes.

Remove such a column, or correct `known_at` if it only became known later. To
stop training instead of warning, add this line first:

```python
import warnings

warnings.simplefilter("error", forecast.LeakageWarning)
```

## Check your own date functions

A [function of the date](encoders.md) can give answers away too, for example by
looking them up in a table. Each function inside a model is checked like a
column. Its name starts with `time_`, as in the inputs of the model.

```python
smooth = sales.set_index("ds")["y"].rolling(7, center=True, min_periods=1).mean()


def level(date):
    return smooth[date.tz_localize(None)]


encoder = forecast.SequentialEncoder(custom={"level": level})
model = encoder.wrap(forecast.regression(calendar=False))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    forecast.backtest(sales, {"ridge": model}, horizon=7, windows=2)
print(str(caught[0].message).split(" in 1 of")[0])
```

```text
'time_level' can be computed from several targets, up to the one 3 periods later
```

The function averages three days before and three days after each date. A value
counts as known when the longest forecast of its date starts. With a horizon of
7, a function may use targets that are at least 7 days old.

The functions in `transforms` of [`regression`](regression.md) need no check. They
only ever receive values from before the forecast.

## What it compares

The check looks at each `known` and `past` input up to one horizon before and
after its own date, so it also finds tomorrow's value or tomorrow's change. An
offset counts only if the input was known before the period of that target
began. Yesterday's sales are a fair input, and they become a leak when
`known_at` says they were available two days ago.

An input is reported when it leaves under 20% of the target's usual surprise
unexplained in at least one series. The usual surprise is the error of the best
simple guess: the last value, the recent trend, or the value one or seven
seasons ago. In 17 public forecasting tasks with real inputs such as weather, prices
and promotions, the closest input left 55%.

A copy of the target with some blank days counts too. The check looks at the days on
which the target moved, away from both the day before and one season earlier. A copy
equals the target on over 80% of them, and is blank on most of the others. Blank means
zero, or the same value as the day before. `unexplained` is then the share of these
days that differ. A plan that was usually carried out passes, as its exceptions hold
other numbers and most of its free days stay free. Where zeros or repeated values are
common, as in flags, rare orders and shops closed on Sundays, a blank can't be told
apart, and such a copy can be missed.

An input can also combine several targets, such as an average centered on its date, the
total of the coming week or a gap filled with the next known value. These appear with
`combines` under `match`, and `periods_ahead` gives the latest target they use. The
check asks whether targets that came out later explain what is left of the input after
earlier targets, the season and the trend. Averages of past values pass. In a smooth
series, such as meter readings or a slow wave, old values almost give away the next
ones. So the check repeats each match, also one with a single target, with up to five of
the newest targets that were out at the known time. It reports a match only if it still
holds. The same test runs on inputs that keep one value per week or month, for the same
week and for the one before. Last week's total is fair once that week is over. Dated
seven days before each day, it isn't: on Monday it would have been known when last week
had only begun. An input is reported when under 3% stays unexplained. The targets it
tries lie within one season of the input's date, at least 7 and at most 24 periods.

We planted 10 averages, totals, mixes and filled gaps in each of 19 public
datasets. The check found 189 of the 190, and raised no alarm on the real inputs or
on lags and averages of past values. It found a smooth curve drawn through the
whole history in only 9 of the 19.

Flags and other inputs with a few levels are skipped unless the target has as
few. An open or closed flag can explain most of a store's sales without giving
them away.

The check reads the newest 400 rows of up to 200 evenly chosen series, or 50 for
combined targets. It can miss a leak spread over several columns, a strongly curved
relationship, a copy in other units with blank days or a value revised after the date
you recorded. An empty result is a good sign and not a proof.

## How many rows it needs

A copy of the target shows from about 20 rows in a series, and shorter ones are
skipped. Averages and totals need more, as the check first removes the season. With a
season of `s` rows that takes `2s + 22` rows for targets up to 3 periods away, and 30
rows without a season.

| Data | Rows for 3 periods either way | Rows for the full range |
| --- | --- | --- |
| Weekly | 30 | 48 for 7 periods |
| Quarterly | 30 | 54 for 7 periods |
| Daily | 36 | 60 for 7 periods |
| Monthly | 46 | 100 for 12 periods |
| Hourly | 70 | 196 for 24 periods |
| Every 15 minutes | 214 | 340 for 24 periods |
| Every 5 minutes or finer | not possible | not possible |

An input with one value per week, month or other block needs 12 blocks in the newest
400 rows instead. So hourly averages of 5-minute data are checked, and daily ones aren't.

`check_inputs` lists an input that couldn't be tested this way as `not checked`. That
is no sign of a leak, so no warning follows. Look at how the column was made.

```python
print(predictor.check_inputs(sales.tail(30)).round(3).to_string(index=False))
```

```text
      input       match  periods_ahead  series  checked  unexplained
       temp not checked              0       0        0          NaN
staff_hours     repeats              0       1        1        0.048
```

## Check features you build yourself

`check_features` takes the function that builds your features. It replaces
every value after a cutoff date, runs the function again and lists features
whose earlier rows moved, because those rows have used later data.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(3)
sales = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=120),
    "y": rng.poisson(20, size=120),
})


def build(frame):
    y = frame["y"]
    return pd.DataFrame({
        "last_week": y.shift(7),
        "week_mean": y.rolling(7).mean(),
        "smooth": y.rolling(7, center=True).mean(),
        "share": y.shift(1) / y.max(),
    })


print(forecast.check_features(build, sales).to_string(index=False))
```

```text
  feature  periods_ahead  rows unique_id         ds
    share            113   113    series 2025-01-02
   smooth              3    20    series 2025-02-15
week_mean              0     5    series 2025-02-17
```

`last_week` passes. `share` divides by the largest value of the whole table,
so it looks up to 113 days ahead. `smooth` is centered and uses the next 3
days. `week_mean` contains the sales of its own date, shown as 0. To fix the
last two, shift the sales first: `y.shift(1).rolling(7).mean()`.

`unique_id` and `ds` name one affected row, and `rows` counts those that were
seen. Return the features with the same index as the data, or with their `ds`
and `unique_id` columns. List inputs that are known in advance, such as planned
prices, in `known=["price"]`, since features may use their later values.

The check tries five cutoffs and runs your function 12 times, so use a small
table. It can miss a leak that shows on other dates only. A column that was
already wrong in your data also passes, which is what `check_inputs` is for.

For labeled rows without a forecast calendar, use the
[feature scan](leakage.md).
