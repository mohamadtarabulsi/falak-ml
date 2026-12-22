# Separate outages from short reporting gaps

A store may miss one report or close for several days. Use `gap_summary`
to check coverage, then `split_gaps` to keep a forecast from training
across a long interruption. Both accept data frames and paths such as
`"sales.csv"`.

```python
import pandas as pd

from falak_ml.forecast import gap_summary, seasonal, split_gaps

sales = pd.DataFrame(
    {
        "ds": pd.date_range("2024-01-01", periods=10),
        "y": [7, 8, None, None, 1, 2, None, 4, 5, 6],
    }
)
coverage = gap_summary(sales)
print(coverage[["observed", "expected", "missing_ratio", "longest_gap"]])

before, after = split_gaps(sales, min_gap_size=2)
print(after.filled[["ds", "left_ds", "right_ds", "filled_y", "available_at"]])

run = after.run(
    {"last": seasonal(1)}, horizon=1, windows=4, ensemble=False, select=False
)
print(run.backtest[["ds", "prediction", "actual", "n_calibration"]])
print(run.leaderboard[["model", "n", "mae"]])
```

Seven of ten reports are present. January 3–4 splits the history. January 7
gets a training value of 3, halfway between January 6 and January 8.

| Forecast date | Prediction | Actual | Prior calibration outcomes |
| --- | ---: | ---: | ---: |
| January 8 | 2 | 4 | 0 |
| January 9 | 4 | 5 | 1 |
| January 10 | 5 | 6 | 2 |

At the January 8 origin the report for that day has yet to arrive. The
model sees data through January 6 and forecasts across the gap. By January
9, the interpolated value and both original reports are available. Use
the returned panel's `run`, `backtest` or `predict` method. Its `frame`
contains real observations only. These three scored outcomes give a mean
absolute error of 4/3. The January 7 fill never enters the leaderboard,
model selection or interval calibration as an outcome.

## Choose the boundaries

- Set `freq` to the shared pandas frequency, such as `"h"`, `"D"` or
  `"MS"`. Timestamps use UTC. The calendar starts at the earliest supplied
  date and ends at the last real target across all IDs. To count trailing
  absences, set `end` to the last expected period. Later blank rows are
  reserved for future features. The default limit of two million ID and
  date pairs includes future rows.
- `gap_summary` reports the first and last observed dates, the missing
  count and ratio, the longest consecutive gap and counts for each reason
  in [inspect_gaps](calendar-gaps.md). Late starts and early ends count
  toward the ratio and longest gap. The denominator is the number of
  expected periods in the shared calendar.
- By default, any missing target breaks the series. Raising
  `min_gap_size` permits shorter interior gaps. With `mode="any"`,
  consecutive dates missing a report from different IDs can trigger one
  break. With `mode="all"`, only dates missing reports from every ID
  count toward a break.
- Every segment begins and ends with all IDs observed. Partial edges are
  trimmed and spans without a complete date are skipped. The iterator
  yields segments in chronological order, including single dates. Check
  that each has enough history for your chosen model and test windows.
  For unrelated calendars use [independent runs](independent.md).
- The default fill limit for each ID is `min_gap_size - 1`. A longer
  retained gap raises an error. For example, `mode="all", max_gap=2`
  splits at every complete outage while allowing an individual store to
  miss up to two consecutive reports. Interpolation uses calendar steps,
  so February and March each count as one monthly step.

## Publication times

`panel.filled` records each donor's date and release time. The replacement
is usable strictly after both reports and the time the absence was known.
By default reports become available one nanosecond before the next period.
Use `available_at` to supply publication times for observed targets and,
optionally, delayed detection times for missing reports.

If using `known`, supply the features and `known_at` for each retained
row, leaving `y` blank for a missing report. Features are never
interpolated. A segment can use supplied future features through the
outage before the next segment. Only features released before the
forecast origin qualify.

Segment boundaries describe the supplied history. In a live replay, form
segments using only reports and absences already visible at each decision
time. For an immediate estimate during a gap, use
[prepare_gaps](calendar-gaps.md) to carry a previous observation forward.
