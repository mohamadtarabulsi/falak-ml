# Train a neural model from a window store

Use `forecast.fit_from_store` when your data lives in a database or in
partitioned files and you can retrieve dated windows on demand. For data
already in a DataFrame, [training datasets](neural-dataset.md) avoid the
cost of repeated reads and validation. Both use the same neural trainer.

## Read slices from SQLite

Install the [neural dependencies](neural.md). This example creates two
short daily series. The first 20 days supply training windows. Days 21
through 23 measure validation error for model selection. Each query
fetches one range from one series.

```python
import sqlite3
from contextlib import closing

import pandas as pd

from falak_ml import forecast

ids = ("north", "south")
model = forecast.neural(
    "gru",
    context=7,
    block_size=3,
    epochs=3,
    stride=3,
    validation_windows=1,
    static_embeddings="auto",
)
with closing(sqlite3.connect(":memory:")) as db:
    db.execute(
        "CREATE TABLE daily (unique_id TEXT, i INTEGER, ds TEXT, y REAL, "
        "PRIMARY KEY (unique_id, i))"
    )
    dates = pd.date_range("2026-01-01", periods=23)
    db.executemany(
        "INSERT INTO daily VALUES (?, ?, ?, ?)",
        (
            (key, i, day.isoformat(), base + i % 7)
            for key, base in zip(ids, (20, 40))
            for i, day in enumerate(dates)
        ),
    )

    def read(key, start, stop):
        return pd.read_sql_query(
            "SELECT unique_id, ds, y, unique_id AS depot, 1 + i AS mass "
            "FROM daily "
            "WHERE unique_id = ? AND i >= ? AND i < ? ORDER BY i",
            db,
            params=(key, start, stop),
            parse_dates=["ds"],
        )

    train = forecast.series_windows(model, dict.fromkeys(ids, 20), read)
    holdout = [read(key, 13, 23) for key in ids]
    fitted = forecast.fit_from_store(
        model,
        train,
        validation=holdout,
        categorical=["depot"],
        sample_weight="mass",
        validation_weight="mass",
    )
    print(fitted.training.validation_mae)

    histories = [read(key, 16, 23) for key in ids]
    for frame in forecast.predict_from_store(fitted, histories, horizon=3):
        print(frame)
```

## Learn a representation for each depot

The query includes the depot ID twice. `unique_id` identifies the series
for window selection. The separate `depot` column lets the network learn a
different embedding for each depot. You can also share a label across
series, such as a region or product family.

Pass `categorical` columns containing either strings or integers per field.
Each label must remain fixed for its series across training and validation.
Falak builds one vocabulary per column across the training store. Prediction
uses the saved vocabulary even when reading a single series. An unseen
label raises an error.

By default, each label gets a one-hot indicator. For many labels use
[`static_embeddings`](neural-panel.md#learn-compact-representations-for-many-stores).
This keeps one input channel per column. Use `"auto"` for inferred widths
or specify one width per column, such as `{"depot": 4}`.

## Weighting targets

The example gives recent observations more weight. Select training and
validation columns independently. Omitting `validation_weight` gives every
validation target equal weight even when fitting with `sample_weight`.
Each selected column must be separate from model inputs and contain
finite, nonnegative numbers on every row. Only target rows contribute
to the loss. Repeated training labels count once per scored lead and
must have consistent weights across windows. The trainer stores one
weight per date and series, skips all-zero training windows, and uses
a single normalization across batches. Each weighted partition must have
at least one positive target weight. Changing weights invalidates a
resumable checkpoint.

## Store contract

A `WindowStore` implements `len(store)` and `store[i]` for zero-based
integer positions. Return one DataFrame for each position. A list of
frames works too. Use a consistent snapshot through all epochs and
resumes. The trainer scans every window before fitting to check splits,
overlapping values, feature releases and static fields. It retains an
index and fingerprints per window and temporarily tracks shared row
hashes. It rereads and checks each sample when forming a minibatch.
Keep reads cheap and indexed. A change to the ordered input or holdout
invalidates a checkpoint.

- Training and validation frames each contain one ID on a regular grid
  with exactly `context + output_chunk_shift + block_size` rows. Include
  skipped rows for [shifted predictions](neural-shift.md).
- `series_windows` accepts row counts for the training partition. It
  indexes each ID from the latest eligible target block backwards by
  `stride`, honoring `max_samples_per_ts` without repeating shorter
  series. For a custom store that selects its own windows, leave those
  two model settings at their defaults.
- Every validation issue must follow the last training target and its
  release across all series. Supply exactly `validation_windows` disjoint
  target blocks per training ID. Histories may overlap. Reserve a later
  test period to measure generalization.
- Pass `known`, `past` and `static` numeric column names as for
  [pooled fits](neural-panel.md). Context observations and future
  features must be released before the first row after the context.
  Provide `known_at` for future features and `available_at` for delayed
  observations.
- For [multi-process CPU training](neural-gloo.md#read-windows-on-demand),
  pass `training_options=forecast.TrainingOptions(distributed=True)`.
  Open one reader per worker on the same immutable snapshot.
- Prediction yields one forecast DataFrame per history and allows
  several IDs per history. When using known features, pass a matching
  store of future frames with `future=`. The usual fitted-model cutoff
  and availability checks apply on every read.
