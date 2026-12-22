# Choose validation dates for a Predictor

Use `tuning_data` when a labeled validation period already lives in its own
file or table. The first prediction starts on its first date. In this example,
two-day forecasts start every three days. The last two dates are reserved
for interval calibration.

```python
import pandas as pd

from falak_ml import forecast

data = pd.DataFrame(
    {"ds": pd.date_range("2025-01-01", periods=30), "y": range(30)}
)
models = {"ridge": forecast.regression(lags=(1,), windows=(), ewm=())}
fit = forecast.Predictor(2).fit(
    data[:20],
    models,
    tuning_data=data[20:],
    step=3,
    calibration_windows=1,
)
assert set(fit.validation_predictions().origin) == set(data.ds[20:27:3])
assert set(fit.calibration_predictions().origin) == {data.ds[28]}
assert fit.predict().ds.min() == pd.Timestamp("2025-01-31")

automatic = forecast.Predictor(2).fit(data, models, windows="auto")
assert automatic.validation_predictions().origin.nunique() == 5
```

**Keep a final test period separate.** Tuning data informs model selection.
Later validation origins may train on earlier tuning observations once
released. The final refit uses the entire supplied history, including
tuning and calibration rows.

## Supply an adjacent suffix

- Supply the same IDs, frequency, features, weights and static values in each
  table. Training starts can differ across series. The suffix must start on
  the next grid date for every ID and contain a complete forecast horizon
  after setting aside calibration. The suffix can be a CSV path.
- Origins advance from the start of the suffix by `step`, one horizon by
  default. Only complete windows count. Trailing dates outside those windows
  still enter the final fit.
- Each origin uses only a contiguous prefix released strictly before that
  origin. A late training label can create a forecast bridge across the
  split. Set `available_at` for delayed targets and supply `known_at` for
  known features. Calibration also excludes late labels from selection.
- Use `tuning_data` without `cutoffs` or `windows`. For irregular dates use
  `cutoffs` on the combined history instead.

## Choose the count automatically

With `windows="auto"` and a single history table, validation ends at the
last eligible date before calibration. The planner fits up to five origins,
spaced by `step`, while keeping at least two horizons of released history
for every series before the first origin. If that is impossible, it tries
one window with at least one released row per series.

`Predictor.fit` and `Predictor.candidates` also check the history required
by recognized recipes. They drop the earliest origins until every remaining
fold meets the minimum. The checks cover seasonal lookbacks, moving
averages, neural context and target blocks, and pooled regression lags and
windows. For each required regression lead, the training pool needs at
least one usable target. The planner checks historical target and feature
release times, gaps since the last released observation and positive
training weights when supplied.

For example, a two-step direct regression with lag 13 needs at least 15
observations in a single series. With 20 daily rows, immediate releases
and step 2, only the origins following rows 16 and 18 qualify. A late
release can reduce this count further. If even the final window fails,
the error identifies a blocking candidate. Numerical fit errors and
requirements particular to custom estimators can still arise at fit time.

If exclusions leave an empty preset, the planner retries with a later
first origin. For example, take 12 daily rows, horizon 2 and the `fast`
preset. Excluding `naive` and `ridge` leaves the weekly seasonal model.
Only the final two origins have a full week of history.

Explicit window counts and cutoffs stay fixed. Omitting `windows` gives
three origins by default and automatic selection with `best_quality` or `best`.
With `on_error="skip"`, a demanding candidate can fail independently.
The planner still requires a nonempty preset after exclusions.
[tune_predictor](predictor-tuning.md) uses a common schedule across trials.
