# Screen features for leakage

`Predictor` [checks its inputs](input-leaks.md) each time it trains. This guide
covers labeled rows for the CSV trainer and your own estimators.

Before fitting, inspect the **development** portion of your labeled
history. Keep the final test period separate. Using its outcomes to
choose features can bias the performance estimate.

```sh
falak-ml scan examples/observations.csv --features signal activity
```

The supplied example produces `"status": "ok"` and exit code 0. For your
own [CSV](training.md), name the outcome with `--target`. List only the
features you intend to use or pass a [schema](schema.md) with `--schema`.
The command needs no estimator or saved model.

If the command reports `"status": "review"` (exit 1), check each finding
against the source records. For example, if yesterday's value was revised
after today's decision, reconstruct the version actually available when
making that decision. Invalid input, including future availability times,
stops the scan with exit 2.

## Interpret the findings

| Reason | Pattern to investigate |
| --- | --- |
| `target_copy` | Every value matches the varying target. |
| `affine_target` | A shift, rescaling or sign change reproduces the target. |
| `class_separation` | One threshold separates all 0 and 1 outcomes in either direction, with at least five examples of each class. |
| `near_perfect_correlation` | Absolute Pearson correlation is at least 0.999. |
| `next_target` | Each value except the last matches the next row's outcome, also after a shift, rescaling or sign change. |
| `unresolved_previous_target` | Each value except the first matches the preceding outcome in the same way, and at least one such outcome resolved after the feature became available. |
| `duplicate_feature` | The feature repeats an earlier column named in `related_feature`. |

For each feature, the scan reports the first matching same-row rule in
table order. The affine check scales each column to the unit interval and
allows an absolute difference of 1e-12. It requires four rows except for
binary complements. Separation and correlation require 20 rows. Duplicate
checks run independently and include constant features.

Adjacent checks require at least eight pairs with varying aligned outcomes
and distinct decision times throughout. A rescaled copy needs 20 pairs, and
in at least five of them an outcome other than the most common one. Run the
checks on one series at a time.
Use per-feature availability in the schema when columns arrive at different
times. With plain CSV the scan uses the row's `available_at`, which can
hide a feature published earlier than the others.

## Inspect the same diagnostics in Python

```python
from falak_ml import dataset, leakage

history = dataset.read_csv(
    "examples/observations.csv", features=("signal", "activity")
)
for finding in leakage.scan(history):
    print(finding.feature, finding.reason, finding.observations)
```

Training rejects exact target copies and simple binary recodings directly.
Use the separate scan for the broader checks. A strong legitimate predictor
or a small sample can also trigger a finding. A clean scan can miss nonlinear
encodings, a rounded copy of the next outcome, combinations of features,
larger time shifts or leakage in the construction of an aggregate. Review publication times, joins and revision
history, and fit preprocessing separately on each training fold.

## Check pull requests with GitHub Actions

Keep a small development fixture in your repository. Replace the path and
feature names in the last line with your own, then save this workflow as
`.github/workflows/leakage.yml`. Keep reserved test rows out of the fixture.

```yaml
name: Screen features
on: pull_request
permissions:
  contents: read
jobs:
  scan:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
        with:
          persist-credentials: false
      - uses: actions/setup-python@v6
        with:
          python-version: "3.12"
      - run: python -m pip install falak-ml==0.10.0
      - run: falak-ml scan examples/observations.csv --features signal activity
```

A finding (exit 1) or an invalid file (exit 2) fails the job. To check the
workflow, copy `target` into `signal` on a test branch. Inspect the finding
in the job log, then restore the original values and rerun the check.
