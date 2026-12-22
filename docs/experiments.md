# Record and replay a walk-forward evaluation

Install the [training dependencies](training.md) and run these commands from
a checkout. Each record needs a new path in an existing directory.

```sh
falak-ml train examples/observations.csv --features signal activity \
  --record linear.json
falak-ml train examples/observations.csv --features signal activity \
  --model forest --record forest.json
falak-ml compare linear.json forest.json
falak-ml verify linear.json examples/observations.csv
```

Both models make 56 held-out predictions across eight folds on this synthetic
series. Read `score_delta` as the second loss minus the first. A negative
value favors the second run. If the selected data, split memberships or
metrics differ, `comparable` is false and the delta is null. Check
`same_dependencies` separately. Comparing losses does not establish
statistical significance.

## Use Python

```python
from falak_ml import dataset
from falak_ml import experiments

data = dataset.read_csv(
    "examples/observations.csv", features=("signal", "activity")
)
result, path = experiments.run("runs", data)
first = experiments.read(path)["folds"][0]
print(first["train_rows"], first["purged_rows"], first["test_rows"])
# 27 1 7
assert experiments.verify(path, data) == result
```

The first 28 days contain one training outcome that ends at the first test
decision. Purging removes that observation. The pooled score weights each
held-out observation equally, even when folds have different sizes.

## What a record preserves

Each JSON file contains a unique ID, UTC creation time, selected column
names, window settings, model parameters, dependency versions, fold counts
and losses. SHA-256 digests cover the parsed numeric values, types, shapes,
row order, UTC timestamps, optional schema and feature publication times,
split indices, model predictions and baseline predictions separately.
Changing CSV quoting or an unused column alone leaves the data digest unchanged.

Keep the original inputs, code and environment. A record contains neither
the individual observations and predictions nor the fitted estimator.
Column names and summary statistics may still be sensitive. Treat digests
as checks for accidental changes. Anyone who can edit a file can also
recompute its checksum. Publication refuses to overwrite an existing path,
requires hard links and sets owner-only read permissions on POSIX.

## Record versions

Format 2 stores both model loss (`score`) and training-only baseline loss
(`reference_score`) for each fold and the entire run. Reading a record
checks the score ranges, fold order, counts and agreement of the pooled
losses with test-row-weighted fold losses. Use the unrounded values for
calculations. Format 1 records remain readable and comparable. To replay
one, use the original package and dependency versions.

## Replay procedure

**Inputs.** A record and the same labeled data. When training with
`--schema`, also supply the original schema to `verify` with `--schema`.

**Output.** The recomputed evaluation. Stop at the first mismatch.

```text
Verify(record, data)
    validate the JSON format and checksum
    require matching data digest, versions and model parameters
    evaluation ← evaluate the saved configuration on data
    for each walk-forward split in order
        require matching membership digest, row counts and both losses
    require matching pooled losses, prediction count and both prediction digests
    return evaluation
```

Replay checks exact values. Different numerical libraries or hardware can
change rounding even when package versions agree. Verification checks the
held-out evaluation only. Any final refit for deployment is separate.

See the [implementation](../src/falak_ml/experiments.py) and
[tests](../tests/test_experiments.py).
