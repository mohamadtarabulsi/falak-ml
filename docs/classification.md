# Forecast a categorical outcome

When tomorrow's outcome is a named state, use a classifier to estimate the
probability of each state. The example below predicts which production line
will run, using recent assignments and a maintenance schedule known in advance.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from falak_ml import forecast

states = ("north", "south", "idle")
days = pd.date_range("2025-01-01", periods=87)
maintenance = (days.day_of_week == 6).astype(int)
assignments = np.where(
    maintenance, "idle", np.where(np.arange(len(days)) % 2, "south", "north")
)
data = pd.DataFrame({
    "ds": days,
    "y": list(assignments[:-3]) + [None] * 3,
    "maintenance": maintenance,
    "known_at": pd.Timestamp("2024-12-01"),
})
options = dict(
    models={"logistic": LogisticRegression(max_iter=1000)},
    classes=states,
    horizon=3,
    known=("maintenance",),
)
run = forecast.run_classification(data, **options, windows=6)
print(run.leaderboard)
print(forecast.classification_scores(run.backtest, by=("horizon",)))
print(run.future[["ds", "prediction", "prob_north", "prob_south", "prob_idle"]])

# Evaluate only on past windows, or refit and predict only the next three dates.
past = forecast.backtest_classification(data.iloc[:-3], **options, windows=6)
future = forecast.predict_proba(data, **options)
pd.testing.assert_frame_equal(past, run.backtest)
pd.testing.assert_frame_equal(future, run.future)
```

## Supply your own data and classifier

Pass a table or local CSV with one label in `y` per date `ds`. Use a shared,
regular calendar across series and add `unique_id` for a panel. Set `freq`
to the appropriate pandas frequency. By default, `known` columns require
numeric values through the forecast horizon, their `known_at` timestamps
and blank future labels. With only past and static features, stop at the
last observation.

Specify all possible classes in advance as distinct strings or integers.
This keeps the feature layout fixed when a new class appears in a holdout.
Every row includes one `prob_<class>` column per state. Unseen training
classes receive zero probability. A fit with just one observed class predicts
that state with certainty. Equal probabilities favor the first class in
the supplied order.

Omit `models` to use extra trees or pass named scikit-learn classifiers with
`predict_proba`. The built-in trees keep at least 10 examples in every leaf.
Trees grown to single examples often give a chance of zero to a state that
then happens, so set `min_samples_leaf` on your own trees too. Each estimator is cloned and trained independently for each
origin and lead, pooling examples across series. The estimator sees contiguous
integer class codes, one-hot lags, the publication delay in periods, numeric
covariates and optional calendar features for the target date. The series ID
identifies rows and does not enter the feature matrix.

## Match inputs to their release times

Suppose each site reports today's outcome and meter reading together.
Tomorrow's planned staffing is announced the day before. Two days ahead
the schedule is unknown. Train a separate classifier for each lead and
request staffing only for the first.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = pd.date_range("2025-01-01", periods=61)
sites = []
for site, size, region in [("A", 40, "east"), ("B", 90, "west")]:
    meter = np.arange(60) % 7
    status = np.where(meter >= 5, "busy", "quiet")
    sites.append(pd.DataFrame({
        "unique_id": site,
        "ds": days,
        "y": [*status, None],
        "meter": [*meter, None],
        "staff": (days.day_of_week < 5).astype(int) + 2,
        "known_at": days - pd.Timedelta(12, "h"),
        "capacity": size,
        "region": region,
        "weight": [*np.where(status == "busy", 2, 1), None],
    }))
run = forecast.run_classification(
    pd.concat(sites, ignore_index=True),
    classes=("quiet", "busy"),
    horizon=2,
    windows=4,
    known=("staff",),
    known_by_horizon={2: ()},
    past=("meter",),
    static=("capacity",),
    categorical=("region",),
    sample_weight="weight",
)
print(run.future[["unique_id", "ds", "horizon", "prob_busy"]])
```

- `known_by_horizon` selects a subset of `known` by scored lead, starting
  at one even with delayed outcomes. Omitted leads use all known features.
  An empty subset needs no future row for that lead. Supply the full
  history of the declared columns and their shared `known_at` timestamp.
- `past` supplies the last reading in the common published history
  at each training and forecast origin. Readings must have been available
  with their labels. If readings arrive later, delay `available_at`
  accordingly.
- `static` supplies numeric metadata and `categorical` one-hot encodes
  string or integer metadata. Both must stay constant within each series.
- `sample_weight` names a nonnegative weight released with each training
  target. Classifiers must accept `sample_weight` in `fit`. A zero weight
  excludes the target from fitting while leaving its published label
  available for later lags. Scoring treats each forecast equally. Weighting
  busy days more heavily can shift predicted probabilities away from actual
  event rates. Check calibration on released holdouts before using them for
  decisions.

## Check what was available

At each test origin, training stops before the first label in any series
whose `available_at` is at or after that origin. By default, a label becomes
available one nanosecond before the start of the next period. The `bridge`
column counts intervening periods. Lag 1 is the most
recent label in the common published history, also shown as `reference`.
The same rule reconstructs lags at each historical training origin.
A training example is dropped if its target-date covariates were unavailable
at that time. Forecasting requires all requested covariates to be published
strictly before the test or live origin.

The default `step` equals `horizon`, so test windows do not overlap.
Smaller steps score every forecast separately, including forecasts for
the same target from different origins. Set `max_history` to cap the number
of published periods used per series.

## Read the scores

The leaderboard sorts by mean log loss in natural units, then by multiclass
Brier score. Both are better when smaller. Log loss floors the probability
of the actual class at float64 machine epsilon. Brier score sums squared
probability errors across classes before averaging over rows, with range
zero to two.

Accuracy counts correct labels as a fraction of all rows. Balanced accuracy
averages recall over observed classes. Macro F1 averages class F1 over the
union of observed and predicted labels. Use `by=("unique_id", "horizon")`
to check these measures separately for each series and lead.

See [Evaluate published labels](classification-evaluation.md) for confusion
matrices, class calibration, release cutoffs and cost-sensitive decisions.
