# Check each feature before training and prediction

A row can combine an order count known at 08:45 with inventory published at
08:59. A single row timestamp cannot tell you which input arrived late. Use
a feature schema when your source retains publication times and identifies
the series, definition and units behind each value.

## Define the inputs

Save this example as `schema.json`. The array order is the model input order.
Each definition requires a unique name and three case-sensitive strings.
Use a stable source identifier, a version that changes with the calculation,
and a unit that distinguishes values such as fractions and percentages.

```json
{
  "features": [
    {
      "name": "orders",
      "source": "order-log",
      "version": "v2",
      "unit": "items",
      "minimum": 0
    },
    {
      "name": "stock",
      "source": "warehouse",
      "version": "v1",
      "unit": "fraction",
      "minimum": 0,
      "maximum": 1
    }
  ]
}
```

The numeric bounds are optional and inclusive. Values must be finite.
For example, `stock=1` is valid and `stock=75` fails. A declared unit of
`percent` also fails, even when the value is within the expected range.

JSON limits must retain their decimal value when read as float64 and
printed again. Trailing zeros are fine. For example, `1e-400` would become
zero and `9007199254740993.0` would become a different integer, so both
fail. At a boundary the reader checks the original CSV digits. A maximum
of `0.3` permits `0.3000` and rejects `0.30000000000000001`, even though
the two inputs round to the same float.

## Record what was known

Save this small input as `history.csv` to check the schema. A feature
named `orders` needs four additional fields on every row. The same rule
applies independently to `stock` and every other selected input.

```csv
decision_time,available_at,label_end,target,orders,orders__available_at,orders__source,orders__version,orders__unit,stock,stock__available_at,stock__source,stock__version,stock__unit
2025-01-02T09:00Z,2025-01-02T08:59Z,2025-01-03T09:00Z,1,80,2025-01-02T08:45Z,order-log,v2,items,0.6,2025-01-02T08:59Z,warehouse,v1,fraction
```

| Column | Required meaning |
| --- | --- |
| `orders__available_at` | When this exact value first became usable. |
| `orders__source` | Source identifier from the upstream record. |
| `orders__version` | Version of the feature definition used for that record. |
| `orders__unit` | Measurement unit as supplied by the source. |

Reserve the four suffixes above for metadata. Feature and target names
cannot end in `__available_at`, `__source`, `__version` or `__unit`.

The reader checks each publication against the row in UTC. The rule is
`feature__available_at <= available_at < decision_time`. A publication at
08:59:01 contradicts this row's 08:59 availability. A publication at 09:00
misses the decision itself. A later correction needs its own publication
time. Preserve the original vintage for historical decisions.

Run this check on the single row without fitting a model.

```python
from falak_ml import dataset
from falak_ml import schema

spec = schema.load("schema.json")
history = dataset.read_csv("history.csv", features=spec.names, schema=spec)
assert history.features == ("orders", "stock")
assert history.x.tolist() == [[80.0, 0.6]]
assert max(history.feature_times[0]) == history.available_at[0]
```

## Train and predict

For a complete run, supply a longer `history.csv` with both outcomes in
each training window and enough dates for at least one test window. Follow
the [training guide](training.md) for installation and window settings.

```sh
falak-ml train history.csv --schema schema.json --save-model demand.joblib
falak-ml predict future.csv --trusted-model demand.joblib
```

Training uses the schema order by default. If supplied, `--features` must
match it exactly. Column order in the CSV can differ. Prediction reads the
schema stored in the trusted model. Supply the same inputs and provenance
fields in `future.csv`, with decisions strictly after the last training
label resolved. Omit `label_end` and `target`. Loading a model can execute
code, so only load artifacts from a trusted source.

In Python, use `dataset.read_csv(..., features=model.features,
schema=model.schema, target=None)` for prediction. A fitted model rejects
a missing or different schema, including changes to bounds. Without a
schema the reader still checks row times and rejects reserved metadata
columns for selected features. Unrelated CSV columns are ignored.

## Understand the limits

Training rejects an input identical to a varying target across the entire
dataset. For 0/1 outcomes it also rejects an exact complement and, when
each outcome appears at least twice, a distinct constant code per class.
A match deserves investigation, especially on a small dataset where
agreement may be coincidental. The check runs with or without a schema.

These checks cannot verify upstream claims, reconstruct missing vintages
or detect every transformation of the target. Keep original publication
records and review how the inputs were computed. Copying expected metadata
from the schema into historical rows defeats the identity check.
