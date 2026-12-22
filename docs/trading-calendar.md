# Forecast on trading days

Stock prices skip weekends, holidays and days when an exchange closes
unexpectedly. Daily steps would ask for prices that never existed, and
filling those days repeats old prices that a model then learns from. Pass
the market's calendar as `freq` and every lag, window and forecast counts
real sessions.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

holidays = ["2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17"]
market = pd.offsets.CustomBusinessDay(holidays=holidays)
sessions = pd.date_range("2024-11-01", "2025-02-14", freq=market)
rng = np.random.default_rng(7)
prices = pd.concat(
    pd.DataFrame(
        {
            "unique_id": ticker,
            "ds": sessions,
            "y": 100 + rng.normal(size=len(sessions)).cumsum(),
        }
    )
    for ticker in ("AAA", "BBB")
)

predictor = forecast.Predictor(horizon=3, freq=market)
predictor.fit(prices, windows=5)
print(predictor.leaderboard()[["model", "mae"]].head())
print(predictor.predict())
```

The history ends on Friday, February 14. Monday is a holiday, so the
forecasts fall on February 18, 19 and 20. A lag of one on Tuesday reads
Friday's price.

## Use an exchange's own calendar

`trading_calendar` accepts exchange codes such as `XNYS` for New York,
`XLON` for London and `XTKS` for Tokyo. It reads them from
[exchange_calendars](https://github.com/gerrymanoim/exchange_calendars),
which you install with `python -m pip install 'falak-ml[calendars]'`.

```text
calendar = forecast.trading_calendar("XNYS", start="2015-01-01")
result = forecast.run(prices, models, horizon=5, windows=8, freq=calendar)
```

That package lists sessions about one year ahead by default. Set `end`
for a later date.

You can also pass the dates themselves. This covers any market, including
one that opens on a special Saturday.

```python
calendar = forecast.trading_calendar(sessions)
print(repr(calendar))
print(calendar.sessions[-1])
```

Include the sessions you want to forecast. A forecast past the last one
raises an error naming the date where the calendar ends.

## Forecast bars inside the day

List the start of every bar for a market that opens and closes. The last
bar of one day is then followed by the first bar of the next session, and
short days need no padding.

```python
opens = sessions + pd.Timedelta(hours=14, minutes=30)
bars = pd.DatetimeIndex(
    [start + bar * pd.Timedelta(minutes=30) for start in opens for bar in range(13)]
)
half_hours = forecast.trading_calendar(bars)
print(forecast.seasonal_period(half_hours))
```

The result is 13, the number of bars in one session.

## Where a calendar works

`Predictor` accepts a pandas offset directly. Other functions, including
`run`, `backtest`, `fit_regression` and `fit_polars`, take the string that
`trading_calendar` returns. The string holds every session, so a saved
model reloads with the calendar it was trained on.

- A session missing from your data is an error that names the date. Set
  [`max_gap`](calendar-gaps.md#fill-gaps-while-comparing-models) if a
  ticker was halted for a day.
- A date that isn't a session is also an error, which catches a calendar
  for the wrong exchange.
- Each value counts as known just before the next session starts. Give an
  `available_at` column when yours arrive later.
- Dates are compared without a time zone. Convert intraday bars to UTC
  before building the calendar and the data.
