# Use figures as they were known on the day

A jobs report covers May, comes out in June and changes again in July. A
backtest that joins today's table on the month gives the model a number
nobody had. `join_published` gives each row the version that was public
before the forecast.

```python
import pandas as pd

from falak_ml import forecast

jobs = pd.DataFrame(
    [
        ("2025-05-31", "2025-06-06 12:30", 139),
        ("2025-05-31", "2025-07-03 12:30", 144),
        ("2025-06-30", "2025-07-03 12:30", 147),
        ("2025-05-31", "2025-08-01 12:30", 19),
        ("2025-06-30", "2025-08-01 12:30", 14),
        ("2025-07-31", "2025-08-01 12:30", 73),
    ],
    columns=["ds", "published_at", "jobs"],
)
days = pd.DataFrame(
    {"ds": ["2025-06-06", "2025-06-09", "2025-07-07", "2025-08-04"]}
)
print(forecast.join_published(days, jobs, lags=(0, 1)))
```

These are the thousands of jobs added in the United States as
[first reported and later revised](https://www.bls.gov/bls/news-release/empsit.htm).

- June 6 has no figure, because the report came out at 12:30 that day.
- July 7 sees 147 for June and 144 for May. Both looked healthy.
- August 4 sees that June was really 14. A backtest that gave July 7 the
  number 14 would have known about the slowdown a month early.

## Train on it

Set `horizon` to your longest forecast. For five days ahead, each row then
uses what was public five forecast rows earlier, so the same column is safe
at every lead. Falak checks `known_at` again at each forecast date.

```python
import numpy as np

rng = np.random.default_rng(4)
days = pd.bdate_range("2023-01-02", periods=520)
months = pd.date_range("2022-10-31", periods=30, freq="ME")
growth = rng.normal(size=30)
first = pd.DataFrame(
    {
        "ds": months,
        "published_at": months + pd.Timedelta(5, "D"),
        "growth": growth + rng.normal(0, 0.5, 30),
    }
)
final = first.assign(
    published_at=months + pd.Timedelta(60, "D"), growth=growth
)
versions = pd.concat([first, final])
sales = pd.DataFrame({"unique_id": "store", "ds": days})
known = forecast.join_published(sales, first, horizon=1)["growth"]
sales["y"] = 10 + 3 * known.fillna(0) + rng.normal(0, 0.3, 520)

ahead = forecast.future_frame(sales, horizon=5, freq="B")
table = pd.concat([sales, ahead], ignore_index=True)
table = forecast.join_published(table, versions, horizon=5)
table = table.dropna(subset="growth")
result = forecast.run(
    table,
    {"with report": forecast.regression(), "last week": forecast.seasonal(5)},
    known=["growth"],
    horizon=5,
    windows=8,
    freq="B",
)
print(result.leaderboard[["model", "mae"]])
```

[`future_frame`](future.md) adds the dates to forecast, so the join also
fills in what is public today.

## Settings

- `match="latest"` uses the newest period published so far. Use it for
  economic reports and company results. `match="date"` uses the figure for
  the row's own date. For a weather forecast that is updated daily, see
  [below](#weather-forecasts-that-change-every-day).
- Add `unique_id` to the published table for figures that belong to one
  series, such as company earnings. Without it, every series shares them.
- Times are compared in UTC, and a release at the exact start of a forecast
  is too late. If a source gives only a date, use the end of that day.
- Leave a cell empty when a version did not include that figure. The earlier
  version stays in use.

The Philadelphia Fed keeps the
[past versions of major U.S. economic figures](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/real-time-data-set-for-macroeconomists).
Read a source's terms first. Those of
[FRED and ALFRED](https://fred.stlouisfed.org/legal/) don't allow use with
machine learning.

## Sales that are corrected later

Shops report sales the next morning and send the final count days later.
Keep both rows. Give each one the time it arrived in `available_at`.

```python
rng = np.random.default_rng(7)
days = pd.date_range("2025-01-06", periods=120)
shops = []
for shop in ["east", "north", "south", "west"]:
    level = 100 + rng.normal(0, 3, 120).cumsum()
    sold = level + 25 * (days.day_of_week >= 5) + rng.normal(0, 4, 120)
    shops.append(pd.DataFrame({"unique_id": shop, "ds": days, "y": sold}))
final = pd.concat(shops, ignore_index=True)
final["available_at"] = final["ds"] + pd.Timedelta(6, "D")
first = final.assign(
    y=0.9 * final["y"], available_at=final["ds"] + pd.Timedelta(30, "h")
)
sales = pd.concat([first, final])

recipe = forecast.regression()
live = forecast.backtest_staggered(sales, recipe, horizon=7, windows=8)
today = final.drop(columns="available_at")
naive = forecast.backtest_staggered(today, recipe, horizon=7, windows=8)
print(f"as known then: {forecast.scores(live)['mae'].iloc[0]:.1f}")
print(f"today's table: {forecast.scores(naive)['mae'].iloc[0]:.1f}")
```

```text
as known then: 13.7
today's table: 6.6
```

The second test looks better because it reads counts that nobody had yet.
Each forecast in the first test uses the newest count that arrived before
it. Both are compared with the final counts.

- The same table works in `forecast.run`, `backtest`, `predict`,
  `predict_staggered` and `fit_delayed`.
- `run`, `backtest` and `predict` stop every series at the earliest missing
  report. The staggered functions and `fit_delayed` stop each series at its
  own.
- `run` judges a past forecast only once its final count has arrived. If
  corrections take longer than the tested past, `auto` picks the first model
  and there are no intervals. Use more windows, or leave out the late
  corrections.
- To correct a day in a saved fit, pass the new row to its `update()`. You
  can also send the whole table again.
- Two rows for one day with the same time raise an error, even if they are
  equal.
- Add up single orders before you use them here, as in
  [this example](cleaning.md#turn-orders-into-daily-or-weekly-totals). Only the
  newest row of a day counts, so a day with five orders would lose four.
- `forecast.auto` takes the rows of one day for single orders and adds them up
  or averages them. Give it only the newest row of each day.

## Weather forecasts that change every day

A weather service publishes a new forecast for next Friday every morning.
Keep one row for each day and each forecast. `known_at` tells when the
weather forecast came out.

```python
days = pd.date_range("2025-01-06", periods=120)
heat = rng.normal(15, 5, 120)
sales = pd.DataFrame({"ds": days, "y": 50 + 3 * heat + rng.normal(0, 4, 120)})
morning = days + pd.Timedelta(5, "h")
weather = pd.concat(
    pd.DataFrame(
        {
            "ds": days,
            "known_at": morning - pd.Timedelta(ahead, "D"),
            "temp": heat + rng.normal(0, 0.6 * ahead, 120),
        }
    )
    for ahead in range(1, 8)
)
past = forecast.backtest(
    sales.merge(weather, on="ds"),
    {"weather": forecast.regression(), "last week": forecast.seasonal(7)},
    known=["temp"],
    horizon=7,
    windows=8,
)
print(forecast.scores(past)[["model", "mae"]])
```

A forecast for tomorrow reads yesterday's weather forecast for tomorrow, and
a forecast for next Friday reads the less certain one for next Friday. The
model learns from the newest weather value that each past day has. If you
keep only the last weather forecast of each day, Falak refuses the table,
because that one came out after the sales forecast. `join_published` with
`match="date"` also works, but gives all seven days a weather forecast that
is seven days old.

To forecast the coming week with `run` or `predict`, add its days with an
empty `y` and the weather forecasts you have today.

Many tables only hold the measured weather of past days. No forecast could
have used a value that was measured afterwards, so Falak finds almost no day
to learn from and says so. Give the past rows an early `known_at`, such as the
first date of the table, to learn from them anyway. This is fine for the next
forecast. Don't trust a backtest on such a table. It reads measured weather
and looks too good.
