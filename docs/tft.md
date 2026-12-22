# Train and inspect a temporal fusion forecast

Suppose a station publishes its event schedule before the month begins.
A large event on Friday might affect Thursday's demand. With
`full_attention=True`, the network can learn that relationship from the
published schedule across a forecast block.

Follow the [neural setup](neural.md) first. This example holds out three days,
supplies their event schedule without their demand, then checks the saved model
against the original before scoring.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from falak_ml import forecast

day = np.arange(36)
event = (day % 4 == 0).astype(float)
data = pd.DataFrame({
    "unique_id": "station",
    "ds": pd.date_range("2026-01-01", periods=len(day)),
    "event": event,
    "known_at": "2025-12-01",
    "y": day % 7 + 2.5 * event + day / 4,
})
history, held_out = data.iloc[:-3], data.iloc[-3:]
future = held_out.drop(columns="y")
recipe = forecast.neural(
    "tft", context=8, block_size=3, epochs=2, calendar=False,
    hidden_size=8, hidden_continuous_size=3, num_attention_heads=2,
    lstm_layers=2, full_attention=True, add_relative_index=True,
)
model = recipe.fit(history, known=["event"])
expected = model.predict(history, horizon=3, future=future)
with TemporaryDirectory() as folder:
    path = Path(folder) / "station.npz"
    model.save(path)
    loaded = forecast.load_neural(path)

result = loaded.predict(history, horizon=3, future=future)
pd.testing.assert_frame_equal(result, expected, check_exact=True)
scored = result.merge(held_out, on=["unique_id", "ds"], validate="one_to_one")
assert len(scored) == len(held_out)
print("Mean absolute error", (scored.prediction - scored.y).abs().mean())

report = loaded.report(history, horizon=3, future=future)
positions = report.selection.query("feature == 'relative_index'")
print(positions.groupby("stage").weight.mean())
later = report.attention.query("key_ds > query_ds")
print(later[["query_ds", "key_ds", "weight"]])
```

## Choose the architecture

These settings apply to `forecast.neural("tft", ...)`. The model width is
`max(4, hidden_size)`. The defaults preserve the original network for earlier
archives.

| Setting | Default behavior | What changes |
| --- | --- | --- |
| `num_attention_heads` | One head | Splits the model width across heads. The positive head count must divide the width evenly. |
| `hidden_continuous_size` | Model width | Embeds each numeric channel in this many dimensions before variable selection. A different positive width adds a learned projection. |
| `categorical_embedding_sizes` | One channel per category level | Learns a vector of the specified width for each level. Provide one positive integer width per static categorical column. |
| `lstm_layers` | One layer | Stacks 1 to 32 recurrent layers in each of the encoder and decoder. |
| `full_attention` | False | Lets each query attend to later positions within the same forecast block. |
| `add_relative_index` | False | Adds a normalized time position to the encoder and continues it in place of the decoder's usual lead number. |

The relative index lets both parts of the model locate a step within a
window even when no calendar or schedule is available. For eight past
observations the encoder receives 0, 1/7, …, 1. With two skipped days
(`output_chunk_shift=2`) the decoder starts at 10/7. Each recursive block
resets this clock. A single past observation gets position zero and future
positions advance in whole steps. The selection report names both channels
`relative_index`.

By default, a query can attend to history, earlier forecast positions and its
own position. In full mode, later positions supply known inputs and lead
numbers. They never supply observed future targets. Only use values available
at the origin. Provide `known_at` to enforce the publication time. A requested
horizon that cuts a block short can change the earlier predictions in full
mode. Use a consistent block size and horizon for training comparisons and
serving.

The reported attention weights average the heads. A positive weight tells
you the model used a position in its attention calculation. It does not
establish the effect of a particular event. To measure the model response,
change only the event schedule and predict again with the same weights.
[Resuming training](neural-training.md) checks the architecture settings even
when a change would leave tensor shapes unchanged.

## Learn an embedding for each station zone

Suppose two stations share a published event calendar, with a different
response in each zone. Fit one model on both histories, using the `history`
frame from the first example.

```python
panel = pd.concat([
    history.assign(zone="east"),
    history.assign(unique_id="wharf", zone="west", y=2 * history.y),
], ignore_index=True)
zoned = forecast.neural(
    "tft", context=8, block_size=3, hidden_size=8, epochs=2,
    categorical_embedding_sizes={"zone": 2},
)
fit = zoned.fit(panel, known=["event"], categorical=["zone"])
schedule = fit.future_frame(panel, horizon=3).assign(
    event=0.0, known_at="2026-01-01"
)
print(fit.predict(panel, horizon=3, future=schedule))
selection = fit.report(panel, horizon=3, future=schedule).selection
zones = selection.query("feature == 'category:zone'")
assert not zones.empty
print(zones.groupby("stage").weight.mean())
```

Each zone gets a two-dimensional vector. Training updates the same table
through the encoder and decoder. Each stage learns its own projection
and assigns one selection weight to the whole zone field per time step.
The input pipeline still builds one-hot channels to index the table, so
its memory use grows with the number of distinct levels.

Declare every embedded field in `categorical` and every categorical field
in the width mapping. Values must stay constant within each series.
New series can reuse fitted levels. An unseen zone requires a fresh fit.
Saving and reloading keeps both the vocabulary and the learned vectors.
