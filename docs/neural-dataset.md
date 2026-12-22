# Reuse neural training windows and forecast inputs

Choose this workflow to inspect each training example, choose a custom
subset of windows or compare several networks on the same inputs. For
a single training run, see [Train once and forecast](neural.md) for
installation and the shorter `fit` interface.

From the repository root, prepare one dataset for two architectures.
Here both models learn from the most recent 28 eligible issue dates
per series. The last two seven-day blocks remain reserved for validation.

```python
import torch

from falak_ml import forecast

data = "examples/daily.csv"
settings = dict(context=21, block_size=7, validation_windows=2, epochs=3)
gru = forecast.neural("gru", **settings)
lstm = forecast.neural("lstm", **settings)
windows = gru.training_dataset(data)
latest = windows.index.groupby("unique_id").tail(28)
recent = windows.select(latest.index)
print(recent.index.head())

loader = torch.utils.data.DataLoader(recent, batch_size=8)
batch = next(iter(loader))
assert batch["history"].shape == (8, 21)
assert batch["target"].shape == (8, 7)

first = gru.fit_from_dataset(recent)
second = lstm.fit_from_dataset(recent)
inputs = first.prediction_dataset(data, horizon=10)
for model in (first, second):
    result = model.predict_from_dataset(inputs, batch_size=1)
    print(model.training.validation_mae, result.head())
    assert len(result) == len(inputs.index)
```

For large static vocabularies, choose
[`static_embeddings`](neural-panel.md#learn-compact-representations-for-many-stores)
when creating the recipe. Build the dataset with that same recipe and
supply `categorical` fields. Each such field occupies one channel in
the training windows. The vectors are learned during fitting.

## Inspect or select training examples

Each position in `windows.index` identifies one series and the **first
target date** of its forecast block. `select` takes distinct zero-based
positions, keeps canonical order and recomputes any training weights.
The original validation split, static categories and full training cutoff
stay fixed. To move the cutoff earlier, slice the source before preparing
the dataset. Resuming a checkpoint also requires the same selected starts.

Preparation accepts the same frequency, feature roles and `sample_weight`
as `fit`. It applies `stride` and `max_samples_per_ts` before checking each
simulated issue date. A window requires all preceding target releases and
all known inputs through the last predicted date strictly before its
first target date. This extra check can exclude training windows that
ordinary `fit` would use with inputs released by the fit cutoff. Fewer
windows can cost more accuracy than late plans do, so compare both. If
reporting is always a full period late, no such windows exist. Use the
[ordinary forecast workflow](neural.md) to forecast across a release gap.

The in-memory dataset holds a padded panel, overlapping tensor views and
eligible start positions. The trainer gathers one minibatch at a time.
Indexing one example returns copies of CPU tensors before model scaling.

| Key | Contents |
| --- | --- |
| `history` | Context target values, oldest first |
| `target` | Next block of target values |
| `past_features` | Input channels through the context |
| `future_features` | Forecast block channels with observed-only values and their availability flags zeroed |
| `weight` | Per-target weights with mean one over selected training occurrences |

Channel order is known inputs, optional calendar terms, observed-only
channels with their flag, numeric static features and one-hot categories.
Numeric channels keep their original units. The network scales them with
the level and spread of its training rows.
A PyTorch loader can consume these samples for custom experiments.
`fit_from_dataset` takes the prepared Falak dataset directly and manages
shuffling, minibatches and held-out scoring. Recipes can change architecture
or optimizer while sharing context, block size, calendar setting, validation
windows, stride and per-series cap.

## Batch future predictions

Supply history and any required `future=` rows once to
`prediction_dataset`. For known inputs, fill the keys from
`first.future_frame(data, horizon=10)` with values and `known_at` dates
before the forecast origin. Keep intermediate rows for series that ended
earlier. The dataset groups series by gap length. Its length counts
series, and its index lists the requested forecast dates only.

Each call to `predict_from_dataset` rechecks the model cutoff, feature
schema, context length and calendar setting. If the horizon ends inside a
block, prepare the inputs for a [conditional TSMixer](neural-tsmixer.md) with
that model itself, since it reads all dates of the block.

The batch size limits series per forward batch. The default uses the
training batch size. Use `output="quantiles"` for a quantile model or
`output="parameters"` for a parametric likelihood. The default returns point
forecasts.
