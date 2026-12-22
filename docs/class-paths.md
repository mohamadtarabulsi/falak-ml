# Forecasting sequences of categorical outcomes

How likely is a machine to stay in an alert state for two consecutive days?
Daily class probabilities alone cannot answer this question. Fit a chain of
classifiers and count how often the event occurs in the simulated paths.

## Save a model and compare schedules

This example uses daily readings published one day late. The maintenance
calendar is set ten days in advance. Fit once and try multiple schedules at
the same forecast origin.

```python
import numpy as np
import pandas as pd
from falak_ml.forecast import fit_classification, load_classification

dates = pd.date_range("2025-01-01", periods=112)
day = np.arange(len(dates))
meter = np.sin(day / 4) + np.cos(day / 9)
history = pd.DataFrame({
    "unique_id": "pump-1",
    "ds": dates,
    "y": np.select([meter > 1, meter < 0], ["alert", "normal"], "watch"),
    "available_at": dates + pd.Timedelta(1, "D"),
    "meter": meter,
    "scheduled": (day % 7 == 0).astype(float),
    "known_at": dates - pd.Timedelta(10, "D"),
})
fitted = fit_classification(
    history,
    classes=("normal", "watch", "alert"),
    horizon=3,
    known=("scheduled",),
    past=("meter",),
    past_lags={"meter": (1, 3, 7)},
    known_lags={"scheduled": (7,)},
)
fitted.save("pump.json")
model = load_classification("pump.json")

for schedule in ([1, 0, 0], [0, 0, 1]):
    plan = model.make_future_dataframe().assign(
        scheduled=schedule, known_at=model.origin - pd.Timedelta(5, "D")
    )
    daily = model.predict_proba(future=plan)
    print(daily[["ds", "prediction", "prob_alert"]])
    draws = model.sample_paths(future=plan, seed=17, num_samples=10_000)
    alerts = draws.pivot(
        index=["unique_id", "sample"], columns="horizon", values="prediction"
    ).eq("alert")
    print("Chance of an alert on both first days", (alerts[1] & alerts[2]).mean())
```

Use the real publication time of each plan for historical evaluation.
A hypothetical change in the schedule gives a conditional forecast.
It does not identify the effect of performing maintenance.

## Choose different lags for different inputs

Each lag counts back from the last observation available across all series.
Lag 1 selects that observation and lag 7 selects the one six periods before
it. A reporting delay moves all these positions back. Here the model uses
three readings of the meter, one historical schedule flag and the plan
for each date being forecast.

* `lags` controls the history of the class labels.
* `past_lags` replaces the default lag of 1 for each listed past input.
* `known_lags` adds historical plan values. Use `known_by_horizon` separately
  to control which plans for target dates enter each classifier.

These settings work in fitting, forecasting and rolling evaluation. Choose
distinct positive lags per column and provide enough history for the longest
lag and the forecast horizon. During fitting, each historical plan must have
been published before that training example's forecast origin. A late plan
disqualifies that example even when the target date's plan is available.

## Use categories in schedules and observations

Use `categorical_known` for labels available ahead of time, such as a
maintenance plan. Use `categorical_past` for labels recorded after a reading,
such as the machine's operating mode. These columns accept strings or
integers. A mode numbered 20 carries no implied ordering relative to mode 10.

```python
readings = history.assign(
    service=np.where(history.scheduled == 1, "inspect", "run"),
    mode=np.where(history.meter > 0, 20, 10),
)
classifier = fit_classification(
    readings,
    classes=("normal", "watch", "alert"),
    horizon=3,
    categorical_known=("service",),
    categorical_past=("mode",),
    past_lags={"mode": (1, 3)},
    known_lags={"service": (7,)},
)
plan = classifier.make_future_dataframe().assign(
    service=["run", "inspect", "run"],
    known_at=classifier.origin - pd.Timedelta(2, "D"),
)
print(classifier.predict_proba(future=plan)[["ds", "prob_alert"]])
```

Each lead learns a vocabulary for every scheduled field and lag using
eligible training rows. Late plans, zero-weight targets and reserved
validation rows cannot introduce new levels. Prediction rejects unfamiliar
labels in required inputs. A field omitted by `known_by_horizon` for a given
lead can be left blank for that date.

LightGBM and CatBoost classifiers use native categorical columns. The
built-in logistic model and other classifiers get one indicator per level.
The saved logistic model includes the levels needed to score new schedules.

## Try a different classifier

Use the same estimator settings for rolling evaluation and for the live
model. This example uses a random forest to learn nonlinear responses to
the meter readings.

```python
from sklearn.ensemble import RandomForestClassifier
from falak_ml.forecast import backtest_class_paths, classification_scores

options = dict(
    classes=("normal", "watch", "alert"),
    horizon=3,
    known=("scheduled",),
    past=("meter",),
    past_lags={"meter": (1, 3, 7)},
    known_lags={"scheduled": (7,)},
    estimator=RandomForestClassifier(
        n_estimators=60, max_depth=5, random_state=7, n_jobs=1
    ),
)
rows = backtest_class_paths(history, windows=4, step=3, **options)
print(classification_scores(rows))
print(rows.groupby("origin").conditional_log_loss.sum().mean())

forest = fit_classification(history, **options)
plan = forest.make_future_dataframe().assign(
    scheduled=[1, 0, 0], known_at=forest.origin - pd.Timedelta(5, "D")
)
print(forest.predict_proba(future=plan))
draws = forest.sample_paths(future=plan, seed=17, num_samples=1000)
```

Pass an unfitted, cloneable scikit-learn classifier with `predict_proba`.
Falak trains a fresh clone per lead and origin, with observed classes
encoded as consecutive integers. It aligns `classes_` back to the supplied
vocabulary before combining probabilities. Set `chain=False` for independent
leads. Use the estimator's own regularization settings. For weighted fits
its `fit` method must accept `sample_weight`.

Custom classifiers stay in memory. The JSON format supports the default
logistic model only. Refit custom classifiers from the original data and
keep the estimator settings, random seed and package versions for reuse.

## What the model learns

- Supply the complete vocabulary as distinct strings or integers. Labels
  such as `(-4, 11, 205)` are categories with no implied order. Each
  lead assigns zero probability to classes absent from its training targets.
  A single observed class yields a constant prediction.
- By default each lead uses its own standardized, L2-regularized logistic regression
  pooled across series. `inverse_penalty` controls the inverse strength of
  regularization. Inputs include one-hot lagged states, reporting delay,
  optional calendar features and any selected covariates. Use
  `known_by_horizon` to select planned inputs separately for each lead.
  See [classification inputs](classification.md) for feature roles.
- The first scored lead uses only origin information. Each subsequent
  model also conditions on the preceding scored label. Training examples
  come from the released history. Forecasting integrates over all possible
  preceding labels for exact marginal probabilities. Sampling draws the
  next state conditional on the preceding draw. Series are simulated
  independently. Set `chain=False` for independent leads.
- The forecast origin is the first scored date. Release timestamps must
  precede it. Dates in a reporting gap are skipped. The first prediction
  never conditions on a simulated or actual label from that gap.
- A JSON snapshot stores the class vocabulary, series and dates, reference
  labels and fitted logits for the current origin. It contains no executable
  estimator. Protect the file as model data and refit for a new origin.
  Omit `future` when no planned inputs are used.

## Score whole paths and individual days

For a sequence, sum `conditional_log_loss` over its leads. This is the
negative log of the probability assigned to the observed sequence, with
individual probabilities floored at `1e-15`. The evaluator uses the
preceding actual label to score the appropriate branch only after forming
the forecast. Compare paths of the same length. Lower loss is better.

Use the UCI Bike Sharing archive from the [bike benchmark](forecast-bikes.md).
The thresholds below define three demand bands. Each day's total is
released the next day. The last 364 dates form 52 nonoverlapping weeks.

```python
from zipfile import ZipFile

import numpy as np
import pandas as pd
from falak_ml.forecast import backtest_class_paths, classification_scores

with ZipFile("/tmp/bike-validation.zip") as archive:
    bikes = pd.read_csv(archive.open("day.csv"), parse_dates=["dteday"])
data = pd.DataFrame({
    "unique_id": "bike",
    "ds": bikes.dteday,
    "y": np.select([bikes.cnt < 3000, bikes.cnt < 6000],
                   ["quiet", "steady"], "busy"),
    "available_at": bikes.dteday + pd.Timedelta(1, "D"),
})
for chain in (False, True):
    rows = backtest_class_paths(
        data, classes=("quiet", "steady", "busy"),
        horizon=7, windows=52, step=7, chain=chain,
    )
    print(classification_scores(rows))
    loss = rows.groupby(["unique_id", "origin"]).conditional_log_loss.sum()
    print("Mean weekly log loss", loss.mean())
    print("Repeat last released label", (rows.reference == rows.actual).mean())
```

| Method | Daily accuracy | Daily log loss | Weekly log loss |
| --- | ---: | ---: | ---: |
| Repeat last released label | 56.0% | — | — |
| Independent logistic models | 52.7% | 1.076 | 7.534 |
| Logistic chain | 51.1% | 1.112 | 6.561 |

The chain gave more probability to the observed weekly sequences on
average. Repeating the latest released band was the most accurate daily
decision on these dates. That baseline supplies only a hard label.

## Choose a stopping round from earlier forecasts

Use the same pump history to give missed alerts more weight. This example
uses scikit-learn 1.7 or newer for explicit histogram boosting validation.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from falak_ml.forecast import validated_classifier

weighted = history.assign(cost=np.where(history.y == "alert", 3.0, 1.0))
recipe = validated_classifier(
    HistGradientBoostingClassifier(
        min_samples_leaf=5, max_iter=100, random_state=12
    ),
    validation=14,
    patience=4,
)
checked = fit_classification(
    weighted,
    estimator=recipe,
    sample_weight="cost",
    classes=("normal", "watch", "alert"),
    horizon=3,
)
audit = checked.validation_report()
assert (audit.last_release < audit.validation_start).all()
print(audit[["horizon", "purged_rows", "training_weight", "validation_weight"]])
print(checked.predict_proba()[["ds", "prediction", "prob_alert"]])
```

For each lead, the last 14 distinct eligible issue dates form the validation
set. All series with the same issue date stay together. The classifier trains
on earlier dates after removing examples whose target or preceding state in
the chain was still unpublished at the first validation date. The report
includes the last training release, date ranges, row counts and total weights.
A class seen only in validation raises an error. Use a longer training history
or fewer validation dates. If all labels in both sets agree, the forecast is
constant and the split still appears in the report.

Falak keeps the estimator trained on the earlier examples. Use the same
recipe in `backtest_class_paths` or in a `models` mapping passed to
`backtest_classification` to measure performance on separate later outcomes.
The inner split is rebuilt at every issue date. Set `patience` for histogram
boosting or LightGBM. Other classifiers can consume explicit validation via
`X_val` and `y_val`, `eval_X` and `eval_y`, or `eval_set`, with stopping
configured on the estimator. When supplying weights, choose an estimator
that accepts them for both training and validation.
