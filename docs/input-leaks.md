# Catch inputs that already contain the answer

A column filled in after the fact can hold the value you want to predict. Past
accuracy then looks excellent, and new forecasts fail because the column isn't
filled in yet. `Predictor` looks for this every time it trains.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = pd.date_range("2025-01-01", periods=120)
rng = np.random.default_rng(3)
sales = pd.DataFrame({
    "ds": days,
    "temp": rng.normal(20, 5, size=120),
    "known_at": days - pd.Timedelta(days=30),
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

An input can also combine several targets, such as an average centered on its
date, the total of the coming week or a gap filled with the next known value.
These appear with `combines` under `match`, and `periods_ahead` gives the latest
target they use. The check asks whether targets that came out later explain what
is left of the input after earlier targets, the season and the trend. Averages of
past values pass. The same test runs on inputs that keep one value per week or
month. An input is reported when under 3% stays unexplained. The targets it tries
lie within one season of the input's date, at least 7 and at most 24 periods.

We planted 10 averages, totals, mixes and filled gaps in each of 19 public
datasets. The check found 189 of the 190, and raised no alarm on the real inputs or
on lags and averages of past values. It found a smooth curve drawn through the
whole history in only 9 of the 19.

Flags and other inputs with a few levels are skipped unless the target has as
few. An open or closed flag can explain most of a store's sales without giving
them away.

The check reads the newest 400 rows of up to 200 evenly chosen series, or 50 for
combined targets, and needs 20 rows per series. It can miss a leak spread over several columns, a strongly
curved relationship or a value revised after the date you recorded. An empty
result is a good sign and not a proof.

For labeled rows without a forecast calendar, use the
[feature scan](leakage.md).
