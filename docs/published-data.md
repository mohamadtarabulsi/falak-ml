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
  the row's own date, for example a weather forecast that is updated daily.
- Add `unique_id` to the published table for figures that belong to one
  series, such as company earnings. Without it, every series shares them.
- Times are compared in UTC, and a release at the exact start of a forecast
  is too late. If a source gives only a date, use the end of that day.
- Leave a cell empty when a version did not include that figure. The earlier
  version stays in use.

[ALFRED](https://alfred.stlouisfed.org/) lists every past version of U.S.
economic data with its publication date.
