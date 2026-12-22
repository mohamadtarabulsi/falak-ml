# Add a trailing feature and reuse its history

[The example script](../examples/add_feature.py) computes `signal_gap` by
subtracting the mean of the previous three signals from the current one.
For values 1, 2, 3 and 8, the first gap is 6. The window includes the
current observation, so its signal must be known before the decision.

From the repository root, install with `python -m pip install -e .`. Use
fresh output paths in an existing directory. A failed run leaves no partial
CSV, and a successful run preserves the input columns and their order.

## Start with row timestamps

The included examples declare a single availability time per row.

```sh
python examples/add_feature.py examples/observations.csv train_gap.csv
python examples/add_feature.py examples/future.csv predict_gap.csv \
  --history examples/observations.csv
```

The first command uses three rows to fill the window. The second reads
earlier raw signals from `--history` and writes both new rows. History can
include outcomes even when the new rows are unlabeled. Supply at least
three earlier observations for each series in the new file. If any series
lacks sufficient history, the command fails.

Use `--group-by station` to maintain independent windows per station.
Group keys are exact, printable strings without surrounding whitespace.
For example, `01` and `1` identify different stations. Within each series,
decision times must increase strictly, including across the file boundary.
Sort the source by decision time in UTC so that all emitted rows stay
chronological. Different groups may share a decision time.

All timestamps need a UTC offset or `Z`. A row's
`available_at` must precede its own `decision_time`, including in history.
The output uses the latest availability in the window. See the
[training guide](training.md) for fitting and predicting with these files.

## Track each input separately

When the CSV contains feature metadata, pass a JSON schema. Include the
raw input and the new feature. Here is a small example for checking the
calculation. It produces too few rows to evaluate a model.

Save this as `gap.json`.

```json
{
  "features": [
    {
      "name": "signal",
      "source": "sensor",
      "version": "v1",
      "unit": "ratio",
      "minimum": 0,
      "maximum": 10
    },
    {
      "name": "signal_gap",
      "source": "signal_gap.v1(signal@sensor:v1:ratio,4)",
      "version": "v1",
      "unit": "ratio"
    }
  ]
}
```

Create two small CSVs with synthetic publication times. For real data, use
the recorded time each observation first became usable. A later revision
of an old measurement needs its own publication time.

```python
import csv

from falak_ml import schema

signal, gap = schema.load("gap.json").features
for path, start, values in (
    ("past.csv", 9, [1, 2, 3, 8]),
    ("new.csv", 13, [10, 7]),
):
    with open(path, "x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["decision_time", "available_at", "signal", *signal.columns]
        )
        for hour, value in enumerate(values, start):
            decision = f"2025-03-01T{hour:02}:00Z"
            known = f"2025-03-01T{hour - 1:02}:50Z"
            writer.writerow(
                [decision, known, value, known, "sensor", "v1", "ratio"]
            )
```

Reuse that same schema and the raw history for the next two decisions.

```sh
python examples/add_feature.py past.csv past_gap.csv --schema gap.json
python examples/add_feature.py new.csv new_gap.csv --schema gap.json \
  --history past.csv
```

Read the outputs with the same feature names and order. The new gaps
are approximately 5.667 and 0.

```python
from falak_ml import dataset
from falak_ml import schema

spec = schema.load("gap.json")
for path in ("past_gap.csv", "new_gap.csv"):
    data = dataset.read_csv(path, features=spec.names, schema=spec, target=None)
    print(data.x.tolist())
```

Every dependency in both files must have matching `__source`, `__version`
and `__unit` cells. Each `__available_at` must be at or before the row's
`available_at`. The derived time is the latest publication of the values
and group keys actually used in the window. The row time advances if
necessary and never moves earlier. This assumes immediate computation.
Account for any additional processing delay before using the feature.

The script preserves unrelated fields. It checks the inputs it uses and
the result against their schema entries. The dataset reader checks all
features selected for modeling. Use the same ordered model schema when
training and predicting. A categorical grouping key may be included in
the rolling schema without numeric bounds. Leave it out of the model
schema unless you have encoded it as a numeric feature.

## Define a different calculation

Use `features.rolling_source` to generate the exact source string for your
schema. It includes the declared formula identifier, input name, source,
version, unit, window length and optional grouping key. Changing any of
these requires updating the schema. The function escapes punctuation
within those fields automatically.

```python
from falak_ml import features
from falak_ml import schema

signal = schema.load("gap.json").features[0]
source = features.rolling_source("sum.v1", signal, 2)
total = schema.Feature("total", source, "v1", "ratio")
spec = schema.FeatureSchema((signal, total))

features.add_rolling_feature(
    "new.csv",
    "totals.csv",
    column="signal",
    name="total",
    window=2,
    transform=sum,
    history="past.csv",
    schema=spec,
    formula="sum.v1",
    target=None,
)
```

The transform receives a tuple from oldest to newest and must return one
finite number. An integer result must fit exactly in float64. Keep the
transform deterministic and use only those values. The library verifies
the formula ID you supply. It cannot inspect the
function's behavior, so change the ID whenever you revise the calculation.

To group a custom feature, pass the key's schema entry to
`rolling_source(..., group_by=station)`, include it in the rolling schema
and set `group_by=station.name` in `add_rolling_feature`. Keep outcomes and
their resolution times out of inputs and grouping keys. Set `target` to
the outcome name when using labeled data.
