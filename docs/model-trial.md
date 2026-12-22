# Try a new model before you switch

A new model that wins on past dates can still lose next month. `ModelTrial`
runs it beside the live one on the same future dates. It logs both forecasts
before the outcomes arrive, then tells you to switch, to keep the live model
or to wait, and about how long.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(7)
days = pd.date_range("2024-01-01", periods=142)
week = np.tile([0, 5, 10, 20, 15, 5, -10], 21)[:142]
sales = pd.concat(
    pd.DataFrame(
        {"unique_id": store, "ds": days, "y": 90 + week + rng.normal(0, 6, 142)}
    )
    for store in ("north", "south", "west")
)
past = sales[sales["ds"] < days[100]]
live = forecast.Predictor(2, metric="mae").fit(
    past, {"yesterday": forecast.seasonal(1)}, windows=3
)
new = forecast.Predictor(2, metric="mae").fit(
    past, {"last_week": forecast.seasonal(7)}, windows=3
)

folder = TemporaryDirectory()
trial = forecast.ModelTrial(
    live, new, Path(folder.name) / "trial.db", replay=True
)
for day in days[100:]:
    trial.predict()
    trial.update(sales[sales["ds"] == day])
    if day in (days[103], days[120]):
        print(trial.report().verdict)
print(trial.report())
folder.cleanup()
```

`replay=True` is only for trying it on dates that have passed. Leave it out
in real use, and the clock decides which forecasts count.

```text
Not enough yet, at least 5 more days. Outcomes are in for 3 of the 8 dates
needed for a first look.
Not enough yet, about 3 more weeks at this rate. The new model's error is
38.7% lower over 20 dates.
Switch to the new model. Its error is 39.7% lower over 41 dates. After 35
dates it was clear that the gain is more than the 1% you asked for.
This is a replay of past dates, not a live trial.
1 forecast date waiting for outcomes, starting with north on 2024-05-22.
```

## Use it every day

1. Open the trial with both models and the same file. The file remembers
   everything logged so far.
2. Call `trial.predict(future)`. It returns the live forecast, so your
   application works as before.
3. When outcomes arrive, call `trial.update(data)`, print `trial.report()`
   and save `trial.live` and `trial.candidate`.

Either model can be a `Predictor` or a `LivePredictor`. If the new model
fails, you get a warning and the live forecast is returned as usual.

## Compare with a forecast from elsewhere

Give a name to a model that runs in another system or a spreadsheet. Log the
forecasts and the outcomes yourself.

```python
folder = TemporaryDirectory()
trial = forecast.ModelTrial(
    "spreadsheet", "Falak", Path(folder.name) / "trial.db", freq="W-MON"
)
monday = pd.Timestamp.now().normalize() + pd.offsets.Week(weekday=0)
shops = pd.DataFrame({"unique_id": ["north", "south"], "ds": monday})
trial.record(
    shops.assign(prediction=[120, 80]), shops.assign(prediction=[126, 77])
)
trial.observe(shops.assign(y=[125, 78]))
print(trial.report())
folder.cleanup()
```

To log many dates at once, add a column `origin` with the date each forecast
was made.

## Decide from a file of past forecasts

If you kept the forecasts of both models, replay them. The file needs a date,
the outcome and one column per model. Add the item if there are several, and the
day each forecast was made if a forecast covers several dates. The columns are
found by their usual names, and the report says which ones it used.

```bash
falak-ml model-trial forecasts.csv --live old --new new --min-gain 0.02
```

The report, the error on every date and the log are written to
`forecasts-model-trial`. The answer is only as honest as the file. Both
columns must hold what the models said before the outcomes were known.

## What the log refuses

- A second forecast for the same date. The first one counts.
- A forecast of a date whose outcome is already recorded.
- A changed outcome. If no outcome will ever come, record it with `y`
  missing, and the row is left out for both models.
- Edits to the file. Each entry is chained to the one before by its
  fingerprint, so reading fails if one was changed or removed. Someone who
  rewrites the whole file can still forge it.

A forecast logged after its first period has ended, by UTC time, is marked
`late` and doesn't count. `trial.forecasts` lists every row with its time.

When the new model has no forecast, the live one stands in for it. A model
can't look better by failing on hard dates.

## How it decides

The unit is a forecast date. Errors are averaged over series and steps first,
because stores that share a holiday aren't separate evidence. The error is
the metric of the live predictor.

- `min_gain=0.01` asks for a gain of more than 1%. Raise it if switching is
  costly. A higher bar takes longer to clear.
- `confidence=0.95` holds however often you look. An ordinary test at 5%
  that is repeated every day finds a winner between two equal models far
  more often.
- The answer never changes back. Dates keep counting in the report.

In simulated trials of 200 to 365 days, where the true gain was exactly the
smallest one asked for, 2.5% to 4.5% of the trials wrongly said switch. They
covered 5 and 20 series, forecasts of 1 and 7 days, quality that drifts
slowly, noise that comes in bursts, and a new model that is usually 5% better
but far worse one day in 25. With 7-day forecasts, a daily test that ignores
their overlap was wrong in 29% to 51%.

Real gains took this long to confirm, with one forecast a day and
`min_gain=0.01`:

| True gain | Series | Days ahead | Found within 200 days | Usual wait |
| --- | --- | --- | --- | --- |
| 6% | 20 | 7 | over 99% | 81 days |
| 4% | 20 | 7 | 70% | 156 days |
| 7% | 5 | 1 | 66% | 159 days |
| 6% | 5 | 7 | 56% | 185 days |

Even a huge gain needs about a month of daily forecasts, as above. Longer
forecasts overlap more, so the first look comes after 8 dates or four full
forecast lengths, whichever is later. For weekly or monthly forecasts expect a
wait of a year or more, and [compare the models on past dates](no-change.md)
first.

The wait in the report assumes that the gain stays as it is. In the first row
above, half of the estimates made on day 40 or 60 were 5% too low to 28% too
high.
