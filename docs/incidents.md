# Detect incidents across multiple series

Two meters can both read within their usual ranges and still disagree in
a way that warrants investigation. Use `fit_joint_detector` to find unusual
combinations without incident labels. When you have a reviewed incident
log, `fit_event_aggregator` learns which signals together predict an event.
Both produce one decision per date across the selected series.

## Catch unusual combinations

In this example two meters agree until the last day. Both readings on
that day have appeared many times. The pair has never occurred together.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2025-03-01", periods=60)
level = np.arange(len(dates)) % 4
readings = pd.DataFrame(
    {
        "unique_id": np.repeat(["east", "west"], len(dates)),
        "ds": dates.append(dates),
        "available_at": dates.append(dates),
        "level": np.tile(level, 2),
    }
)
readings.loc[len(readings) - 1, "level"] = 0

cutoff = dates[52]
detector = forecast.fit_joint_detector(
    readings, columns=["level"], as_of=cutoff, calibration=20
)
alerts = detector.score(readings)
print(alerts[["ds", "anomaly_score", "p_value", "is_anomaly"]].tail(2))
assert detector.n_history == 32
assert alerts.is_anomaly.tolist() == [False] * 7 + [True]
assert alerts.p_value.iloc[-1] == 1 / 21
```

The default Mahalanobis distance measures how far the vector lies from
the training mean, accounting for correlations. The detector standardizes
each coordinate using training statistics and adds 0.01 to the diagonal
of the population covariance in standardized units. This keeps the
distance defined even for perfectly correlated sensors. A thin singular
value decomposition avoids a full covariance matrix when signals
outnumber training windows. A deviation orthogonal to the training
span still contributes to the distance, scaled by the regularizer.

For several distinct operating modes, use `method="kmeans", clusters=2`
and adjust the number of clusters to your process. This scores distance
to the nearest fitted center in the same standardized units. K-means
uses five initializations with a fixed seed. The cluster count cannot
exceed the number of distinct training vectors.

The last `calibration` complete windows before the cutoff form a reference
set. The distance model trains on at least two earlier windows whose
inputs were available strictly before the first calibration window began.
Overlapping or late training windows drop out. For a new distance, the
empirical upper-tail rank is

```text
p_value = (1 + count of reference distances >= new distance)
          / (1 + size of reference set)
```

A rank at or below `alpha` raises an alert. At the default 0.05, reserve at
least 19 windows for calibration. Serial dependence, overlapping windows
and shifts in operating conditions can change the false alarm rate.
Measure it on later reviewed events and refit when the process changes.

## Monitor forecast errors

Supply a backtest and select a model and horizon. Omitting `columns`
uses signed errors, actual minus prediction, for every series. Choose a
trailing window to capture short sequences. Here each vector contains
two consecutive errors from each meter.

```python
history = readings.rename(columns={"level": "y"})
past = forecast.backtest(
    history, {"lag": forecast.seasonal(1)}, horizon=1, windows=45
)
monitor = forecast.fit_joint_detector(
    past, model="lag", horizon=1, window=2, as_of=cutoff, calibration=20
)
decisions = monitor.score(past)
assert len(decisions) == 8
assert decisions.available_at.ge(decisions.ds).all()
```

## Learn how detector votes translate to an incident

Use [per-series detectors](detection.md) to create input scores or votes.
Here a reviewed event corresponds to both meters reading at least two.
The label arrives one day later. The classifier sees only reviews and
signals released before the cutoff. Evaluate on the later dates once
the reviews are in.

```python
from falak_ml.forecast.detection import Detector, detect, detection_scores

checks = detect(
    readings,
    {
        "warning": Detector("fixed", 1, column="level"),
        "high": Detector("fixed", 2, column="level"),
    },
)
reviews = pd.DataFrame(
    {
        "ds": dates,
        "available_at": dates + pd.Timedelta(days=1),
        "is_anomaly": (level >= 2) & (dates != dates[-1]),
    }
)
model = forecast.fit_event_aggregator(
    checks, reviews, columns=["flag_warning", "flag_high"], as_of=cutoff
)
predictions = model.predict(checks)
assert model.n_history == 51
print(predictions[["ds", "event_probability", "is_anomaly"]].tail())
report = detection_scores(predictions, reviews.assign(unique_id="event"))
assert report["n"].iloc[0] == 8
print(report[["n", "coverage", "precision", "recall"]])
```

Give the event log at most one row per date and include both positive
and negative examples. Omit unreviewed dates or leave their boolean
label missing. The default classifier is L2-regularized logistic regression.
Pass a cloneable scikit-learn classifier with `predict_proba` to learn
nonlinear interactions. Its second class must be 1. The predicted
probability triggers an alert at or above `threshold`, default 0.5.
Check performance on held-out dates before choosing a threshold.
For the unsupervised monitor, use `unique_id="joint"` in the evaluation
labels instead.

## Timing and missing signals

- Each row needs `unique_id`, target date `ds` and release time
  `available_at`. Use timezone-naive UTC datetimes. If a row combines
  signals, set its release to the latest time any signal became known.
  For standalone streams, `origin` defaults to `ds` and `horizon` to one.
  Forecasts at the chosen horizon must share an origin across series
  for each target date.
- Fit and evaluation cutoffs are exclusive for releases. Evaluation
  reports only origins at or after the fit cutoff. Set `as_of` in
  `score` or `predict` to replay an earlier view. Without it, every
  supplied release is visible. An alert becomes observable at the
  output's `available_at`, the latest release in the entire window.
- Use the same IDs and column names at evaluation time. Supply earlier
  rows for trailing context. A window covers the last `window` distinct
  target dates present in the input, including the current date. Keep
  scheduled rows for delayed observations. A date absent from every
  series is outside the supplied calendar.
- A missing value, missing series, delayed input or insufficient context
  leaves the decision and its release time missing. Rows with missing
  decisions count as inconclusive in [detection metrics](detection.md).
  A new series needs a new fit.
