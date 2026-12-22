# Train a model on your own data

Suppose you want to predict whether tomorrow's demand will exceed a
threshold. Each row records what you knew when you made the forecast,
when you knew it, and the answer you learned later. A **feature** is an
input such as today's order count. The **target** is the answer, such as
1 for above the threshold and 0 otherwise.

Install the training extra with `python -m pip install "falak-ml[train]"`.
Run the examples from the repository root. They use synthetic data and write
only local files. Use fresh output names in existing directories on a
filesystem that supports hard links. The commands refuse to overwrite files.

## Prepare a CSV

Start with [observations.csv](../examples/observations.csv). Use a UTF-8,
comma-separated file with unique, case-sensitive headers. Include a date,
clock time and offset for each timestamp, such as `2025-01-01T09:00:00Z`.
Sort rows by decision time in UTC, earliest first.

| Field | Meaning |
| --- | --- |
| `decision_time` | When you would make the prediction. |
| `available_at` | When the **last** of this row's inputs became usable. It must be strictly before the decision. |
| `label_end` | When the outcome became known, at or after the decision. Required for training. |
| `signal`, `activity` | Example features. Choose your own names with `--features`. |
| `target` | Outcome column for training. Choose its name with `--target`. |

Supply finite numbers for the selected inputs and answers. Encode
categorical values before use. Unselected data columns are ignored.
Reserved provenance columns require a [feature schema](schema.md). Missing values
in the selected columns stop the run. Never include a copy of the answer
or a measurement published later among the inputs. The checks rely on the
timestamps and column choices you supply. The scanner flags exact
copies of a varying target and simple binary recodings. Training rejects
them. Review each feature independently for other ways it could reveal
the outcome.

Use a [schema](schema.md) to enforce the same source, definition, unit,
feature order and optional bounds at training and inference. Without a
schema, prediction stops if a new absolute value exceeds five times that
feature's largest absolute training value. A feature that was always zero
triggers this check on any nonzero value. This heuristic can miss unit
changes or flag legitimate extremes. Inspect the data first. For deliberate
extrapolation on plain data, call `fitted.predict(data, allow_extrapolation=True)`.
Declared schema bounds always apply. The [monitor](monitoring.md) can
inspect large shifts in plain data. [Run records](experiments.md) let you
check a walk-forward evaluation against the original inputs.

For your own file, replace the path and names below. This example uses
two inputs, `orders` and `inventory`, and a binary outcome named `busy`.

```sh
falak-ml train local/demand.csv --features orders inventory \
  --target busy --model forest --train-days 60 --test-days 7 \
  --embargo-days 1 --predictions local/scores.csv --save-model local/demand.joblib
```

The repository ignores `local/` and new CSV and joblib files by default.
Keep private inputs separate from the tracked example files.

## Choose a model and inspect the results

| `--model` | `--task binary` (default) | `--task regression` |
| --- | --- | --- |
| `linear` (default) | Logistic regression | Ridge regression |
| `forest` | Random forest classifier | Random forest regressor |
| `mlp` | Small neural network classifier | Small neural network regressor |

The linear and neural network pipelines standardize each input using
only the training rows in that window. The forest uses raw features.
The forest and network use a fixed random seed.

1. The first test window starts after the initial training period and
   any gap (`--embargo-days`). Days are 24-hour intervals in UTC.
2. Each window gets a fresh fit. Training decisions must precede the gap
   and their outcomes must be known strictly before the test window.
   Binary targets must be 0 or 1, with both classes in each training set.
3. The model predicts the next window. The training history expands and
   testing moves forward by the test width. Empty splits are skipped.
   A short last window still contributes its observed rows.
4. `--predictions` writes each prediction beside the actual outcome. The
   fold and input row numbers start at zero, excluding the header.
   Binary predictions (`p_1`) are probabilities of 1. The Brier score
   averages their squared errors. Regression uses mean absolute error
   in the target's units. Every test row has equal weight.
5. `--save-model` fits another model on all labeled rows, including former
   test rows, for **later decisions only**. Omit it to evaluate without
   saving. The score describes the earlier fits.

### Did the model improve on a simple forecast?

For each fold, freeze a constant forecast using only the labels that
survive the training cutoff, purging and gap. Binary tasks use the
fraction of positive outcomes. Regression uses the training median.
Score that forecast and the fitted model on exactly the same rows,
including any short final window. The reported loss reduction equals
baseline loss minus model loss. A negative number favors the constant.

In Python, `training.evaluate(...)` returns `score` and `reference_score`.
Each item in `predictions` includes its fold's constant in `reference`.
To compare with a stronger benchmark, use the same decision times and
label availability rules, as in the [rental example](historical.md).
The constant comparison alone does not measure statistical significance.

For a regression example, predict the numeric `activity` column from
`signal` alone. The original `target` column is ignored in this run.

```sh
falak-ml train examples/observations.csv --task regression \
  --model forest --features signal --target activity
```

Timing checks cannot validate the meaning of an outcome or detect all
leaks. Choose your prediction horizon and evaluation plan before comparing
models. Keep an untouched final period if you tune on these scores. The
training command runs walk-forward evaluation. Calibration, model cards
and single-use holdout checks are separate [tools](validation.md#methods-and-references).

## Create a feature and reuse it on new data

You can supply any number of numeric columns, or compute a trailing
feature with [add_feature.py](../examples/add_feature.py). The example
subtracts the mean of the three previous signals from the current one.
The first three rows provide history, leaving 81 rows and 53 held-out
predictions.

```sh
python examples/add_feature.py examples/observations.csv featured.csv
falak-ml train featured.csv --features signal activity signal_gap \
  --save-model gap.joblib
python examples/add_feature.py examples/future.csv later.csv \
  --history examples/observations.csv
falak-ml predict later.csv --trusted-model gap.joblib --output forecasts.csv
```

Use `--group-by symbol` on both feature commands for separate histories
per symbol. Decisions must increase strictly within each series. Supply
`--target` if you renamed the outcome. The helper excludes that column
and `label_end` from both the input and group key. Every output row keeps
the latest feature availability time in its window.

To write your own formula, pass a function that accepts a tuple ordered
from oldest to newest, including the current value. Use only those values.
This example computes the change since the previous observation.

```python
from falak_ml import features


def change(values: tuple[float, ...]) -> float:
    """Returns the difference between two consecutive observations."""
    return values[-1] - values[0]


features.add_rolling_feature(
    "examples/observations.csv", "changes.csv",
    column="signal", name="signal_change", window=2, transform=change,
)
```

## Predict on later rows

Use the same feature definitions and units. The saved model includes its
feature names and fitted preprocessing. It does not include external CSV
feature calculations. For a window of size *n*, pass at least *n* − 1
earlier raw rows per series as history to include every new decision.

The [future template](../examples/future.csv) needs no target or
`label_end`. Every decision must come strictly after the **latest** outcome
used for the final fit. Output goes to the terminal unless you specify
`--output`. Load only files you trust. A joblib file can execute code.
Use the same Python and dependency versions that produced the model.

### Check a saved model before loading

Keep the 64-character hexadecimal SHA-256 printed by `train --save-model`
in a separate trusted run log. Set `MODEL_SHA256` to that value and run
the following command with the model you trained.

```sh
falak-ml predict examples/future.csv --trusted-model baseline.joblib \
  --model-sha256 "$MODEL_SHA256"
```

`monitor` accepts the same flag. Both commands read the file into
memory, check its bytes, then load those exact bytes. A missing or
malformed value after the flag, or a mismatch, stops the command.
Omitting the flag skips the check. A checksum cannot establish who
created a file. Never load a model from an untrusted source.

## Use a custom scikit-learn pipeline

Supply a cloneable, unfitted classifier with `predict_proba` and classes
0 and 1, or pass a single-output regressor with `task="regression"` to
both calls. Put learned transformations inside the pipeline.

```python
from sklearn import linear_model, pipeline, preprocessing

from falak_ml import dataset, training

columns = ("signal", "activity")
history = dataset.read_csv("examples/observations.csv", features=columns)
later = dataset.read_csv("examples/future.csv", features=columns, target=None)
model = pipeline.make_pipeline(
    preprocessing.RobustScaler(),
    linear_model.LogisticRegression(max_iter=500),
)
evaluation = training.evaluate(history, model=model)
print(evaluation.metric, evaluation.score)
fitted = training.refit(history, model=model)
print(fitted.predict(later))
```

Keep every learned transformation inside the pipeline so each fold fits
it on training rows alone. For example, wrapping a previously fitted
classifier's `predict_proba` in a `FunctionTransformer` can carry held-out
labels into the next fit. Training rejects frozen estimators, methods bound
to scikit-learn estimators and `functools.partial` arguments that retain
estimators. Check custom cloning logic, closures and external caches yourself
for retained training data.

Custom steps receive one UTC decision time per prediction batch. Tied
decisions can share a batch. Avoid learning from that batch if you need
each prediction to depend only on its own inputs.

The Python API rejects masked entries and integers that lose precision
when converted to `float64` in features, targets or model outputs. For
example, rounding `2**53 + 1` to `2**53` can hide a one-unit forecast error.

See the [algorithm notes](algorithms.md) and [training tests](../tests/test_training.py)
for details on the time boundaries and supported outputs.
