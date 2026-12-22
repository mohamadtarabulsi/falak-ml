# Train one neural model on unequal histories

Use `neural(...).fit(...)` to share the same network across series. The
training table can have different starts and ends. Each series must be
regular at the declared frequency. A training example uses a full context
and target block from a single series. Longer histories supply more
examples. Padding contributes neither observations nor loss.

A series with fewer than `context + block_size` rows, plus any validation
blocks, holds no example. `fit` leaves it out and names it in a warning. The
fitted model can still forecast it once it has `context` rows. For even
shorter series, set [min_history on a Predictor](short-items.md).

Install [PyTorch and the forecast extra](neural.md) and try two daily series.

```python
import pandas as pd
from falak_ml import forecast

dates = pd.date_range("2024-01-01", periods=12)
data = pd.DataFrame({
    "unique_id": ["A"] * 12 + ["B"] * 9,
    "ds": [*dates, *dates[1:-2]],
    "y": range(21),
    "promo": [day % 2 for day in range(21)],
    "known_at": "2023-12-01",
    "returns": [day % 3 for day in range(21)],
    "size": [100] * 12 + [200] * 9,
    "kind": ["school"] * 12 + ["office"] * 9,
})
model = forecast.neural("gru", context=4, block_size=2, epochs=1)
fitted = model.fit(
    data,
    known=["promo"],
    past=["returns"],
    static=["size"],
    categorical=["kind"],
)
future = fitted.future_frame(data, horizon=3).assign(
    promo=1, known_at="2024-01-09"
)
result = fitted.predict(data, horizon=3, future=future)
print(result)
```

A ends on January 12 and B ends on January 10. Both forecasts start on
January 13. B needs two intermediate predictions to reach that date. The
future table includes eight rows to cover those steps. The returned
forecast includes six rows, January 13 through 15 for each series. A
large gap increases computation and compounds recursive forecast errors.

Pass `bridge=True` to `predict` to also get January 11 and 12 for B. Each
series then starts on the day after its own last row, and
`result.groupby("unique_id").head(3)` holds three days per series. The
network has seen dates after January 10 from A, so score such a forecast
on data that is later than all of the training rows.

Training stores all series in one table that is as wide as the longest
history. A fit on 400 series of 100 rows and one of 20,000 rows took 570 MB,
against 90 MB for 400 series of 150 rows. If one history is far longer than
the rest, keep its latest rows with `data.groupby("unique_id").tail(1000)`.

## Choose the input columns

- `known` contains numeric schedules such as promotions. Supply the full
  future grid including any intermediate dates, with `known_at` strictly
  before the shared forecast origin. Leave out `future` if there are no
  scheduled columns. Training reads every plan
  published by the end of the history, also one that came out after the
  first date of its window. [training_dataset](neural-dataset.md) leaves
  such windows out.
- `past` contains numeric observations such as returns. They share the
  target's publication time `available_at`, which defaults to one
  nanosecond before the next period. A
  mask distinguishes a real zero from a missing future observation. The
  decoder receives no observed values from the prediction period. The later
  blocks of a long forecast use the average over the context of the series
  in their place. A `block_size` that covers the whole horizon avoids this.
- `static` and `categorical` describe each series. Repeat the same value
  on every history row. Categorical columns default to one-hot encoding and
  reject unseen levels. Use attributes known before the forecast origin.

Leave numeric columns in their own units. The fit measures the level and
the spread of each one on the training rows and stores both with the
weights. Forecasts are the same for prices in cents and in dollars, or
after adding a constant to a column, up to rounding. All series share the
scale of a column. A `known` value counts by its distance from the mean
over the context. Repeat the usual price of a store as a `static` column
if its level matters.

A column that never changes in the training rows has no effect on
forecasts, whatever its later values are. [Fine-tune](neural-transfer.md)
or refit the model once the column has changed.

`fitted.save("network.npz")` and `forecast.load_neural("network.npz")`
preserve the network, channel order and vocabulary. Call `fitted.predict`
with at least `context` rows per series to reuse the weights with new
observations. Every supplied observation must be available before the
shared origin, which must also follow the training cutoff. If a training
value comes out later than the end of the history, `fit` stops all series
before that date.

For regular panels, see [mixed inputs at rolling origins](joint-neural.md#compare-mixed-inputs-at-rolling-origins).
Supply the fitted model's feature groups to `run`, `backtest`, `predict`
or `probabilistic`.

For internal validation with `validation_windows > 0`, cut the training
series at the earliest last date of any series first, or leave out series
that ended long ago. This keeps the validation boundary aligned across
series so later labels cannot enter another series' training windows. Use
the full available history for prediction.

## Learn compact representations for many stores

A one-hot input adds a channel per store to every training window. With
`static_embeddings`, each categorical field takes one input channel.
The model looks up a trainable vector for that field on each forward
pass. You still need room for a table with one vector per training label.

Try it on the two stores above. Use a separate column if the series ID
is also a meaningful category.

```python
stores = data.assign(store=data["unique_id"])
recipe = forecast.neural(
    "gru", context=4, block_size=2, epochs=2,
    static_embeddings={"store": 4, "kind": 2},
)
trained = recipe.fit(
    stores, known=["promo"], past=["returns"],
    static=["size"], categorical=["store", "kind"],
)
print(trained.predict(stores, horizon=3, future=future))
```

Choose one positive vector width per categorical field, or pass
`static_embeddings="auto"` to infer widths from training vocabulary
sizes. For one or two labels the width is one. Larger vocabularies use
`min(round(1.6 * n**0.56), 100)` for `n` labels. For example, a field
with 10,000 stores has 10,000 rows of 100 parameters each. TFT projects
each vector into its variable selection layers. Use only one of
`static_embeddings` and TFT's `categorical_embedding_sizes`.

The training vocabulary and learned vectors travel with the saved model.
Use the same labels during validation, prediction and fine-tuning. For
new stores, choose shared attributes such as region or store type, or
refit with the expanded vocabulary.

## Simulate paths through the gap

Use a likelihood or quantile model to draw possible outcomes. The same
inputs work with a model restored from disk.

```python
distribution = forecast.neural("deepar", context=4, epochs=1).fit(
    data,
    known=["promo"],
    past=["returns"],
    static=["size"],
    categorical=["kind"],
)
paths = distribution.predict_samples(
    data, horizon=3, future=future, num_samples=500, seed=7
)
totals = paths.groupby(["unique_id", "sample"]).prediction.sum()
print(totals.groupby("unique_id").quantile([0.1, 0.5, 0.9]))
```

Each path first simulates any missing periods up to the common issue
date. Only the three requested dates appear in the results. Sum a path
before taking quantiles to estimate the distribution of a three-day
total. For per-date marginal quantiles, pass
`quantiles=[0.1, 0.5, 0.9]` to `predict_samples`. Count models use the
empirical inverse CDF to preserve integer outcomes.

Series are simulated independently. Matching sample numbers across IDs
do not imply shared shocks. Keep the same panel, seed and device for
repeatability. Each group of series with a different bridge length uses
a separate random stream. These are raw model draws. Use
[rank calibration](neural.md) on aligned panels to adjust marginal coverage
from held-out data.

## Inspect attention and variable selection

Fit a temporal fusion model on the same data. Inspect the features the
model weighted most often and the dates each step attended to.

```python
traced = forecast.neural("tft", context=4, block_size=2, epochs=1).fit(
    data,
    known=["promo"],
    past=["returns"],
    static=["size"],
    categorical=["kind"],
)
report = traced.report(data, horizon=3, future=future)
print(
    report.selection.groupby(["stage", "feature"])
    .weight.mean()
    .sort_values(ascending=False)
    .head()
)
attention = report.attention
print(attention[attention.query_ds >= attention.origin].head())
```

The report replays attention on a copy of the fitted network in prediction
mode. Each row identifies the series, shared forecast origin and first date
of the prediction block. Blocks include intermediate steps before the
shared origin. Later blocks can use earlier predictions in their history.

- `attention` shows weights averaged across heads. For each query, weights
  across keys sum to one within rounding error. In `tft`, a forecast date
  can attend to the context and the decoder through that date. In
  `transformer`, it attends to the context.
- `patchtst` reports attention between historical patches for each input
  channel. A patch runs from `query_start` to `query_ds` or `key_start`
  to `key_ds`, inclusive, excluding padding. These queries refer to
  history, so the example's forecast-date filter does not apply.
- `selection` shows `tft` variable weights per date for the encoder and
  decoder. Weights sum to one across features per stage and date within
  a block. An unavailable past feature still has a channel in the decoder,
  with its input set to zero. Other architectures return an empty selection
  table.

For quantile networks, each `condition` identifies a separate pass at
the specified probability before output sorting. Attention tables grow
quadratically with the number of tokens in self-attention. Request a
subset of series for large panels, preserving the shared forecast origin.
These weights describe the model's internal routing. Use
[perturbation tests](explain.md) to measure how changing an input
affects forecast errors.
