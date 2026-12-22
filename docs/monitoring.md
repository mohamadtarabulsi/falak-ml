# Monitor a fitted model

Use `monitor` to check a batch of later decisions against a fixed training
period. You can check features and predictions as soon as they arrive.
Rerun with outcomes to see whether prediction errors have also changed.
Each run reads the model and the batch without updating either.

## Start with the synthetic example

Follow the [training setup](training.md), then run these commands from the
repository root. Choose a fresh filename for the model. Load only a file
you trust because deserializing it can execute code.

```sh
falak-ml train examples/observations.csv --features signal activity \
  --save-model reference.joblib
falak-ml monitor examples/future.csv --trusted-model reference.joblib
```

The model records 84 training observations and 56 held-out predictions from
walk-forward evaluation. The second command prints JSON. With just two new
decisions the sample is too small to issue alerts. Expect
`"status": "insufficient_data"` and exit code 3. The drift estimates are
still available for inspection.

Use the same features, units, availability rules and optional
[feature schema](schema.md) as training. All decisions must come strictly
after the latest training label end. For plain CSV files the monitor
allows large changes in magnitude so you can diagnose a possible unit
change. Check the raw inputs before relying on those predictions.

## Check outcomes as they resolve

Save the following synthetic replay as `later.csv`. It includes both
outcomes so you can check what was known on two different days.

```csv
decision_time,available_at,signal,activity,label_end,target
2025-03-27T09:00:00Z,2025-03-27T08:58:00Z,0.2,44,2025-03-28T09:00:00Z,1
2025-03-28T09:00:00Z,2025-03-28T08:58:00Z,-0.1,52,2025-03-29T09:00:00Z,0
```

```sh
falak-ml monitor later.csv --trusted-model reference.joblib \
  --labeled --as-of 2025-03-28T09:00:00Z --max-loss-increase 0.05
```

Only the first outcome counts toward loss. Repeat with
`--as-of 2025-03-29T09:00:00Z` and both count. Both runs still have too few
samples for an alert. Times require a UTC offset. The default cutoff is
the last decision in the batch. A decision after the cutoff is an error.
A label counts when its `label_end` is at or before the cutoff.

For live data, omit `--labeled` until your file has numeric targets and
label ends for every row. Unlabeled reports have zero resolved and pending
counts. Avoid inserting guessed outcomes. If labels arrive at different
speeds, the earliest resolved subset can give a biased estimate of loss.

## Read the report

- `feature_drift` compares each feature separately. `prediction_drift`
  compares current predictions with held-out predictions. Walk-forward
  models used less history than the final model, so their predictions
  may differ even under stable conditions.
- `loss` is the mean squared error of class 1 probabilities for binary
  tasks (Brier score) or mean absolute error for regression.
  `loss_increase` subtracts the held-out mean loss from current loss.
  Negative values indicate improvement. Unavailable results are `null`.
- `target_drift` compares resolved outcomes with all reference outcomes.
  For binary labels it measures the absolute change in the positive rate.
  `loss_drift` compares individual losses against held-out losses. This
  can flag a change in the spread of errors even if mean loss is stable.
  Either drift measure can rise when predictions improve. Enable alerts
  with `--max-target-drift` and `--max-loss-drift`, each between 0 and 1.
- `bias` averages predictions minus outcomes on resolved rows. Positive
  values mean overprediction. With probabilities, a bias of 0.05 is
  five percentage points. For regression the bias has the target's units.
  `--max-abs-bias` checks the magnitude and reports breaches as `abs_bias`.
  This uses the same rounding allowance as the absolute loss limit.
- `--max-drift` defaults to 0.2. `--max-loss` and `--max-loss-increase`
  are optional. Each check flags values above its limit. To allow for
  floating-point rounding, the positive loss limit has a tolerance of
  two units in the last place of the current loss. A zero loss limit
  remains strict. The increase check allows one such unit, so an increase
  from 0.3 to 0.4 passes a limit of 0.1.
  `--min-samples` defaults to 30 on each side of a comparison. Loss uses
  the number of resolved outcomes. A requested outcome check without
  enough resolved labels appears in `insufficient`.
- Any breach produces `alert` (exit 1), even if another check has too
  few samples. Otherwise any shortfall produces `insufficient_data`
  (exit 3). Passing all enabled checks produces `ok` (exit 0).

The drift statistic estimates the two-sample Kolmogorov–Smirnov distance.
For each stored reference value, the monitor compares the fraction of
observations below it in each batch, then repeats with ties included.
It keeps the largest absolute difference. A drift of 0.2 means a gap
of 20 percentage points. The distance is exact for references with up
to 101 distinct values, including constant features and rare categories.
For more varied inputs, the monitor samples 101 evenly spaced ranks.
This can understate the exact distance by at most one percentage point.
The stored values include the extremes, so treat the snapshot as sensitive.

Select limits by replaying stable periods with realistic batch sizes and
seasonality. Sample counts refer to rows. Repeated readings from one
device or decisions at a single instant can meet the count threshold
while representing very little independent information. Compare similar
cohorts and check for duplicated rows before interpreting an alert.
A drift alert can identify a changed input feed or a different population.
The statistic measures individual distributions and can miss changes in
relationships between features. Check outcome loss separately.

## Use the Python API

```python
from falak_ml import dataset, monitoring, training

names = ("signal", "activity")
history = dataset.read_csv("examples/observations.csv", features=names)
later = dataset.read_csv("examples/future.csv", features=names, target=None)
evaluation = training.evaluate(history)
fitted = training.refit(history, evaluation=evaluation)
report = monitoring.compare(
    fitted.baseline,
    later,
    predictions=fitted.predict(later),
    thresholds=monitoring.Thresholds(max_drift=0.2, min_samples=30),
)
print(report.to_dict())
```

For in-memory batches, features, predictions and resolved outcomes must
be finite and unmasked. The monitor rejects integer arrays when conversion
to double precision would change a value. Pending outcomes may be masked
or set to NaN until they resolve. Supply their actual resolution times
and replace missing values before scoring those rows.

When passing an evaluation to `training.refit`, use the same estimator
settings and selected history as in `training.evaluate`. The checks cover
the unfitted estimator, feature order, numeric values and dtypes, target,
schema and timestamps in UTC. They can catch accidental mismatches. They
cannot verify external state used by custom models or authenticate scores.

For estimators that joblib cannot hash or numeric arrays wider than
64 bits, omit `evaluation` when refitting. Use double precision for
consistent loss and drift comparisons across platforms.
A standalone `monitoring.snapshot` checks the history fingerprint when
available and verifies individual held-out rows and scores. If you supply
handwritten results, verify their model and input history yourself.

Use `monitoring.snapshot(history)` and `monitoring.compare(baseline, later)`
to check features and, with labeled batches, target drift without a trained
model. For regression set
`task="regression"` when creating the snapshot. Supply a matching held-out
evaluation to enable prediction drift, loss drift and loss increase. To assess
the predictions actually sent to users, pass those values in row order
instead of recomputing them with the current model.
