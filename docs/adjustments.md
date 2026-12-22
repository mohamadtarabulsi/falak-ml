# Change a forecast by hand and see if it helped

You know about a promotion or a closed road that a model can't see. An
`AdjustmentLog` applies your change, remembers who made it, when and why, and
keeps the untouched forecast. Once outcomes arrive, it tells you whether the
changes made the forecast better.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from falak_ml import forecast

folder = TemporaryDirectory()
log = forecast.AdjustmentLog(Path(folder.name) / "changes.db", limit=0.5)

tomorrow = pd.Timestamp.now().normalize() + pd.Timedelta(1, "D")
predictions = pd.DataFrame(
    {"unique_id": ["north", "south"], "ds": tomorrow, "prediction": [100, 80]}
)
changes = pd.DataFrame({"unique_id": ["north"], "ds": tomorrow, "new": [125]})
final = log.apply(predictions, changes, who="Dana", reason="promotion")
print(final.drop(columns="ds"))
print(log.changes[["unique_id", "old", "new", "who", "reason"]])
```

```text
  unique_id  prediction  original  adjusted
0     north       125.0     100.0      True
1     south        80.0      80.0     False
  unique_id    old    new   who     reason
0     north  100.0  125.0  Dana  promotion
```

- `predictions` can come from any model or spreadsheet. It needs `ds` and
  `prediction`, and `unique_id` for several series.
- Compute `new` as you like, for example `rows["prediction"] * 1.1` for 10%
  more. Columns `who` and `reason` in `changes` replace the arguments, so one
  table can hold the changes of a whole team.
- `log.apply(predictions)` without changes gives you the current values again,
  also after a restart. A second change to the same value starts from the
  first one.
- `limit=0.5` refuses changes of more than 50% of the untouched forecast.
- `lower` and `upper` move by the same amount as the forecast.

## Did the changes help?

Pass the outcomes to `report`. To check changes from an old spreadsheet, open
the log with `replay=True`, which counts changes to dates that have passed.
Here Dana raises the forecast for real promotions, and Sam follows a gut
feeling.

```python
rng = np.random.default_rng(1)
old = forecast.AdjustmentLog(Path(folder.name) / "old.db", replay=True)
dates = pd.date_range("2024-01-01", periods=80)
rows = pd.DataFrame({"ds": dates, "origin": dates, "prediction": 100.0})
promotion = rng.random(80) < 0.5
sales = rows.assign(y=100 + 30 * promotion + rng.normal(0, 5, 80))
guess = rng.normal(100, 12, 80)

old.apply(
    rows,
    rows.assign(
        new=np.where(promotion, 125, guess),
        who=np.where(promotion, "Dana", "Sam"),
        reason=np.where(promotion, "promotion", "gut feeling"),
    ),
)
report = old.report(sales)
print(report.verdict)
print(*report.notes, sep="\n")
print(report.table[["by", "group", "changes", "gain", "result"]].round(2))
folder.cleanup()
```

```text
Adjustments helped. The error of 80 changed forecasts is 47.6% lower than
without the changes, over 80 forecast dates.
This checks past changes, not live ones.
Clearly helped: person Dana, reason promotion, size 10% to 25%, direction up.
Clearly hurt: person Sam, reason gut feeling.
          by        group  changes  gain         result
0        all          all       80  0.48         helped
1     person         Dana       34  0.84         helped
2     person          Sam       46 -1.58           hurt
3     reason  gut feeling       46 -1.58           hurt
4     reason    promotion       34  0.84         helped
5       size   10% to 25%       53  0.59         helped
6       size     over 25%        2 -7.93  too few dates
7       size    up to 10%       25 -0.13        unclear
8  direction         down       26 -1.36        unclear
9  direction           up       54  0.66         helped
```

`gain` is the share of the error that the changes removed. A negative gain
means they added to it. `report.changes` lists every change with its outcome
and both errors.

## How it is measured

- Each change is compared with the value it replaced. The row for all changes
  compares the final value with the untouched forecast.
- The unit is a forecast date, because changes made on one day often share one
  piece of news. The test is the one in
  [compare_no_change](no-change.md#how-the-test-decides). It needs 8 dates,
  more if forecasts overlap, and it corrects for the number of groups. With
  fewer dates the result is `too few dates`.
- A change made after its period has ended, by UTC time, doesn't count. Set
  `freq`, such as `"W-MON"` or `"MS"`, if your dates aren't daily.
- The file accepts no edits. Each entry is chained to the one before by its
  fingerprint, so reading fails if one was changed or removed. Someone who
  rewrites the whole file can still forge it.

## What to watch out for

- The report covers forecasts that somebody changed. It can't tell what
  happened to the ones nobody touched.
- If staff act on the changed forecast, for example by ordering less stock,
  the sales themselves can follow it. The change then looks better than it was.
- Looking at the report every day and stopping when it says what you hoped
  for makes a false result more likely than 5%. Pick a date to look, such as
  the end of the quarter.
