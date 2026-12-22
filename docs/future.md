# Check the next forecast dates before training

A retailer needs a promotion schedule for each store and each day it plans to
forecast. Generate those dates first. Then check which rows still need a value
or publication time before starting a backtest.

```python
import pandas as pd
from falak_ml import forecast

history = pd.DataFrame({
    "unique_id": "store-7",
    "ds": pd.date_range("2025-01-01", periods=40),
    "y": [35 + day % 7 for day in range(40)],
    "promo": [day % 7 == 5 for day in range(40)],
    "known_at": "2024-12-01",
})
history["promo"] = history["promo"].astype(int)
dates = forecast.future_frame(history, 2)
plan = dates.assign(promo=[1.0, None], known_at="2025-02-08")
needed = forecast.missing_future(history, plan, horizon=2, known=["promo"])
print(needed)
#   unique_id         ds
# 0   store-7 2025-02-11

# The published schedule confirms no promotion on day two.
plan.loc[1, "promo"] = 0.0
assert forecast.missing_future(history, plan, horizon=2, known=["promo"]).empty
result = forecast.run(
    pd.concat([history, plan], ignore_index=True),
    {"ridge": forecast.regression()},
    horizon=2, windows=3, known=["promo"],
    ensemble=False, select=False, level=None,
)
print(result.future[["unique_id", "ds", "prediction"]])
```

A zero is a supplied value. A missing key, a genuine null or a blank CSV field
puts the date on the list once. With `known` set, every selected numeric field
and the row's `known_at` count. Malformed numbers, invalid timestamps, missing
columns on a nonempty table, duplicate keys and unexpected dates raise errors.
The [message](#read-the-message-for-a-wrong-plan) names the series and dates.
Every supplied release must be **strictly before the first forecast date** of
its series, even on later leads. This check covers the submitted future inputs.
The runner checks historical releases again at each backtest origin.

If a value can't arrive in time, [keep a backup model ready](missing-inputs.md).

## Choose the input form

- For a separate schedule, supply only the requested dates and omit `y`.
  Omit `known` on raw data to check keys alone.
- For a single table with blank future targets, call
  `forecast.missing_future(data, horizon=2, known=["promo"])`. Extra embedded
  dates beyond the requested horizon are ignored. A prepared panel supplies its
  frequency and known columns automatically.
- For two files with different headers, pass
  `columns={"sku": "unique_id", "date": "ds", "sales": "y"}` and
  `future_columns={"item": "unique_id", "day": "ds", "posted": "known_at"}`.
  Both helpers accept the same sources as `forecast.read_data`. Returned keys
  are always string IDs and timezone-naive UTC timestamps. When no ID is
  supplied, the default name is `series`.

## Read the message for a wrong plan

`missing_future`, `forecast.run` and every `predict` check the same things. A
wrong plan stops with the series and dates to repair, before any model runs.

```python
wrong = plan.assign(ds=plan["ds"] + pd.Timedelta(hours=6))
try:
    forecast.missing_future(history, wrong, horizon=2, known=["promo"])
except ValueError as error:
    print(error)
# Expected exactly one row per future ID and date. Every ds of store-7 is
# 6 hours later than needed. store-7 starts on 2025-02-10 06:00:00, but its
# first forecast date is 2025-02-10. Dates with a time zone count in UTC.
# Remove the zone with ds.dt.tz_localize(None) if your dates are plain calendar
# days.
```

| Mistake in the plan | What the message tells you |
| --- | --- |
| A missing or repeated row | The series and dates without a row or with several |
| A date outside the forecast | The series, the date and the range the forecast covers |
| Every date shifted | By how much, with the first date you sent and the one needed |
| An unknown series | Its name, some names the forecast covers, and lost leading zeros |
| A blank or a word in a number column | The column, series, date and value |
| A value published too late | Its `known_at` and the first forecast date |

A plan for the whole year has more dates than the forecast needs. Cut it down
with `dates.merge(year, how="left")`, where `dates` comes from `future_frame` or
`make_future_dataframe`. Integer IDs match text IDs with the same digits.

## Different endpoints

Each ID needs regular observed dates at the chosen frequency. The default is
daily in UTC. A series ending on Friday and one ending on Sunday start their
daily forecasts on Saturday and Monday respectively. A delayed target release
can require extra internal predictions before those dates. Keep the requested
schedule unchanged.

```python
second = history.iloc[:-4].assign(unique_id="store-8")
stores = pd.concat([history, second], ignore_index=True)
dates = forecast.future_frame(stores, horizon=2)
schedule = dates.assign(promo=0, known_at="2025-02-01")
assert forecast.missing_future(
    stores, schedule, horizon=2, known=["promo"]
).empty
predictions = forecast.predict_staggered(
    stores, horizon=2, known=["promo"], future=schedule
)
```

For an already fitted regression that predicts a sparse set of leads, use its
`make_future_dataframe` and `get_missing_future` methods to match those leads.
