# Fine-tune Chronos on your panel

Compare full and low-rank fine-tuning with [pretrained forecasts](chronos.md)
on the same historical dates. Fit once more on released history when you want
to save a model. Install the optional dependencies with
`python -m pip install "falak-ml[chronos]"`.

## Compare fresh fits at each origin

Here sales become available the following morning. The weekly price
schedule is known in advance. A forecast made at midnight must bridge one
unpublished day before predicting the seven scored days.

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import prepare, run, seasonal
from falak_ml.forecast.adapt import (
    finetune_chronos,
    finetuned_chronos_model,
)
from falak_ml.forecast.chronos import chronos_model, chronos_quantiles

day = np.arange(119)
dates = pd.date_range("2025-01-01", periods=len(day))
price = np.where(day % 7 == 5, 13, 15)
sales = pd.DataFrame({
    "ds": dates,
    "y": 90 - 2 * price + 8 * np.cos(2 * np.pi * day / 7) + day / 6,
    "available_at": dates + pd.Timedelta(32, "h"),
    "price": price,
    "known_at": dates[0],
})
sales.loc[112:, "y"] = np.nan
result = run(
    sales,
    {
        "weekly": seasonal(7),
        "pretrained": chronos_model(covariates=True),
        "adapted": finetuned_chronos_model(
            steps=1, batch_size=2, covariates=True
        ),
    },
    known=("price",),
    horizon=7,
    windows=2,
    ensemble=False,
    select=False,
)
print(result.leaderboard)
```

Each call starts from the same base weights, samples training windows
from released history and removes the temporary fit after predicting.
Only the median enters the comparison. One step keeps this example small.
Choose the training schedule on earlier origins and reserve a later period
for the final comparison.

## Save a checkpoint and predict quantiles

```python
from pathlib import Path

panel = prepare(sales, known=("price",))
origin = panel.next_date
path = finetune_chronos(
    sales,
    Path("models") / origin.strftime("%Y-%m-%d"),
    known=("price",),
    horizon=7,
    origin=origin,
    steps=1,
    batch_size=2,
)
history, future = panel.window(origin, horizon=7)
predict = chronos_quantiles(path, covariates=True)
rows = predict(history, future, freq=panel.freq)
print(rows[rows.ds >= origin].pivot(
    index="ds", columns="quantile", values="prediction"
))
```

Use a fresh output directory. Keep `config.json`, `model.safetensors`
and `falak_fit.json` together. The manifest records the base checkpoint,
revision, settings, history dates, origin, features and forecast length
including the reporting gap. `losses` holds the training loss of every step,
so you can see whether it still falls. Use
`chronos_model(path, covariates=True)` for a saved median forecaster. Pass
local checkpoints as `pathlib.Path`.

## Know what to expect

Tuning rarely pays off on ordinary series, so no preset does it. We tuned
Chronos-3 small on 55 to 100 public series each of daily and weekly data, with
`lora_rank=8`, `learning_rate=1e-5`, `steps=50` and `batch_size=16`. On later
dates the error fell by up to 2%, and only one of four data sets gained more
than chance allows. Training took 20 to 65 seconds on four processors.
Training all weights with the same settings raised the error by a third or
more. So start with `lora_rank` and compare on past dates before you keep a
tuned model.

## Keep the tuned model in a Predictor

`finetuned_chronos_model` trains again at every forecast. To train once and
serve the result, save the weights with `finetune_chronos` and name their
folder with `checkpoint_model`. Tune on dates before the ones a
[Predictor](predictor.md) scores. A saved fit refuses earlier dates, since it
has already seen them. Here the last two weeks decide between the original and
the tuned weights.

```python
from falak_ml import forecast

last = pd.Timestamp("2025-04-22")
train = sales[sales["ds"] <= last].drop(
    columns=["available_at", "price", "known_at"]
)
weights = finetune_chronos(
    train,
    Path("models") / "tuned",
    checkpoint="amazon/chronos-3-tiny",
    horizon=7,
    origin=last - pd.Timedelta(13, "D"),
    steps=2,
)
tuned = forecast.checkpoint_model("chronos", weights)
predictor = forecast.Predictor(7).fit(
    train,
    {
        "original": forecast.hub_model("chronos", "amazon/chronos-3-tiny"),
        "tuned": tuned,
    },
    windows=2,
)
print(predictor.leaderboard())
predictor.save("tuned.zip", data_only=True)

same = forecast.checkpoint_model("chronos", weights)
restored = forecast.Predictor.load("tuned.zip", checkpoints=[same])
print(restored.predict(model="tuned"))
```

The archive holds the digests of the weights, not the weights. Copy the
folder along with it, and pass `checkpoint_model` with its new place and the
same options to `Predictor.load`. See
[pretrained models in a predictor](checkpoints.md).

`finetuned_model(path)` and `finetuned_quantiles(path)` open the same folder
without repeating these settings. They read `covariates` and
`cross_learning` from the manifest and require the frequency and the order
of the features from training.

## Train related series together

Use `cross_learning=True` with Chronos-2 or Chronos-3 to let each series
attend to the other series in its panel. Here the second store has a
similar pattern and a different sales level. Each sampled example includes
both stores at the same historical origin. A late price announcement at
either store rules that origin out for the entire panel.

```python
stores = pd.concat([
    sales.assign(unique_id="east"),
    sales.assign(unique_id="west", y=sales.y * 1.2),
], ignore_index=True)
joint = finetune_chronos(
    stores,
    Path("models") / "stores",
    known=("price",),
    cross_learning=True,
    horizon=7,
    origin=origin,
    steps=2,
    batch_size=8,
)
store_panel = prepare(stores, known=("price",))
history, future = store_panel.window(origin, horizon=7)
predict_stores = chronos_model(
    joint, covariates=True, cross_learning=True, batch_size=8
)
forecasts = predict_stores(history, future, freq=store_panel.freq)
```

Set `batch_size` to at least the number of series times one plus the
number of known features per series. In this example, two targets and
two price schedules occupy four rows per origin. Eight rows allow two
origins per update. Attention stays within each origin and only the
price schedules can expose future values. Use the same series and flags
when reloading. For a rolling comparison, pass `cross_learning=True`
to `finetuned_chronos_model` so fitting and prediction share that setting.
Both full and low-rank training support this option.

## Choose a checkpoint on held-out history

Reserve the last two eligible sales windows to select the best training
step. The next forecast remains separate for evaluation.

```python
import json

selected = finetune_chronos(
    sales,
    Path("models") / "selected",
    known=("price",),
    horizon=7,
    origin=origin,
    steps=20,
    validation_windows=2,
    patience=3,
    min_delta=0.0001,
)
record = json.loads((selected / "falak_fit.json").read_text())
print(record["validation"]["best_step"], record["validation"]["losses"])
```

Both training functions support validation for Chronos-2, Chronos-3, Bolt
and T5, including low-rank fits. Falak selects disjoint windows that at
least half of the series can use, and whose labels were published in time
for every series. Training uses only history before the first window. Leave at least two forecast lengths
of earlier history, counting reporting delays in each length. Later
validation windows can use earlier observations as context. A previous
Falak fit must end before the first held-out label.

Falak scores the base model at step zero and then about ten times during
the fit, using the model's loss across the held-out panel. With `patience` it
scores at least once every `patience` updates. Here, three updates without
an improvement greater than 0.0001 stop training. Omit `patience` to
run every step. Falak restores the lowest loss even if its improvement
was smaller than `min_delta`. The original weights can win. The exported
model skips a final refit on the reserved data. The manifest records
`origins`, `label_starts`, `label_ends`, `steps`, `losses` and `best_step` under
`validation`. The default `validation_windows=0` keeps all eligible data
for optimization.

Chronos-3 averages several readings of each series: short histories repeated
four times, a mirrored copy and the differences of a trend. The network's loss
sees none of that. In 16 samples of 12 series it promised 3.3% less error on
the held-out windows, where the forecast gained 0.1%. Falak therefore applies
the same quantile loss to the averaged forecast. That takes about six times as
long as the network's loss.

## Reduce optimizer memory with LoRA

Set `lora_rank` on either training function to freeze the checkpoint and
learn low-rank changes to each attention query and value projection.
This works with Chronos-2, Chronos-3, Bolt and T5. For example, use the
panel and forecast origin above to fit a rank-four model.

```python
tuned = finetune_chronos(
    sales,
    Path("models") / f"rank4-{origin:%Y-%m-%d}",
    known=("price",),
    horizon=7,
    origin=origin,
    lora_rank=4,
    learning_rate=1e-3,
    steps=2,
    batch_size=2,
)
predict = chronos_quantiles(tuned, covariates=True)
print(predict(history, future, freq=panel.freq).head())
```

The optimizer stores gradients and moments only for the two factors
per projection. A zero-initialized output factor keeps the starting
forecast unchanged. For an input of width `n` and output of width `m`,
choose a rank `r` with `r * (n + m) < n * m` for every projection.
The update has unit scale (LoRA alpha equals rank). Falak merges it into
the weights before saving, so the result is a full-sized checkpoint
that loads normally without an adapter library. Leave `lora_rank` unset
to train the full network.

The CPU tests compare tuned forecasts before merging with forecasts
from a standard provider reload on small, randomly initialized networks
of all four architectures. A separate two-step check used the
[published Chronos-2 Small weights](https://huggingface.co/autogluon/chronos-2-small/tree/ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a).
Rank four trained 98,304 parameters while freezing 27,934,624. The
largest change from merging and reloading was below `0.000008` across
18 forecast quantiles for two short series.

## Train with missing targets and different first dates

Both functions accept series that start on different dates, blank targets
and absent rows. Chronos reads a gap in the history as missing, and a missing
label adds nothing to the loss. The values that `Predictor(max_gap=...)`
repeats over a gap count as missing too. A series needs at least two forecast
lengths of history and is otherwise left out with a warning. With `known`,
keep a row with a blank `y` for each missing target, because feature values
are never filled.

## Train Chronos-3 with a known schedule

The same functions accept every size of Chronos-3, from
`checkpoint="amazon/chronos-3-tiny"` to `"amazon/chronos-3-large"`. Amazon does
not support tuning Chronos-3: its own `fit` refuses with "Fine-tuning Chronos-3
is not supported". Falak trains the published network with its own loss, so
treat the result as an experiment and
[compare it with the original on later dates](#keep-the-tuned-model-in-a-predictor)
before you use it. In a test of Chronos-3 Tiny on 16 samples of 12 series, 10
steps at a learning rate of 1e-5 raised the error on later dates by 7.7%
(standard error 3.1). With two held-out windows to pick the step, it rose by
1.3% (0.8). The original weights were the better choice.

Falak draws groups of related rows from released history and optimizes the
[network's quantile loss](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos3/model.py)
directly. Each group contains one series and its known features. Attention
stays within the group. Only features supply future inputs, and only the
target supplies labels. The batch size counts rows, rounded down to a whole
number of groups with a minimum of one group.

```python
path = finetune_chronos(
    sales,
    "models/chronos-3",
    checkpoint="amazon/chronos-3-tiny",
    known=("price",),
    horizon=7,
    steps=2,
    batch_size=4,
)
forecast = chronos_quantiles(path, covariates=True)
print(forecast(history, future, freq=panel.freq))
```

## Train Chronos-Bolt and Chronos-T5 without features

For a series with no known future features, compare the two smaller
checkpoints on the same dates. Keep the publication times so every model
trains on the same released values.

```python
target = sales[["ds", "y", "available_at"]]
result = run(
    target,
    {
        "weekly": seasonal(7),
        "bolt": finetuned_chronos_model(
            "amazon/chronos-bolt-tiny", steps=1, batch_size=2
        ),
        "t5": finetuned_chronos_model(
            "amazon/chronos-t5-tiny", steps=1, batch_size=2
        ),
    },
    horizon=7,
    windows=2,
    ensemble=False,
    select=False,
)
print(result.leaderboard)
```

To fit once on the latest released values and save the result, pass the
same identifier as `checkpoint`. Reload the local directory for quantiles.

```python
path = finetune_chronos(
    target,
    "models/bolt",
    checkpoint="amazon/chronos-bolt-tiny",
    horizon=7,
    steps=1,
    batch_size=2,
)
predict = chronos_quantiles(path)
```

## Sampling and optimization

Training checks publication times at each historical forecast origin.
A window is usable only when the input targets and all known features
through its forecast end were published strictly before that origin.
The reporting gap shifts the origin forward by the same number of steps
as in the outer forecast. The publication times must leave every series at
least one usable window.
Both `run` and `finetune_chronos` pass the publication times automatically.
For direct calls to `finetuned_chronos_model`, obtain inputs using
`panel.window(origin, horizon, include_releases=True)`.

For T5, Bolt, Chronos-3 and all low-rank or validation fits, each example
draws a series and then one of its usable origins, both uniformly with
replacement. Cross-learning draws common origins instead. Each origin has at
least one forecast length of history before it and at least one observed
label after it. The model's context length caps the input. AdamW updates the
trainable parameters in float32 with a constant learning rate, weight
decay of 0.01 and gradient norm clipping at 1.

- [Chronos-Bolt](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos_bolt.py)
  computes its multi-quantile loss in normalized units.
- [Chronos-T5](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos.py)
  scales target tokens using the context and learns by teacher forcing
  with token cross-entropy. Short forecast windows omit unused decoder
  steps and the end token to avoid teaching the model to stop early.

## Training boundaries

- Supply a regular CSV or DataFrame, with `unique_id` for multiple series.
  Omit `known`, `known_at` and `covariates=True` for target-only training.
  A label arriving at or after origin truncates every series at that row.
  Future feature values are used at prediction time. The optimizer sees
  only values from the retained history. All selected features, including
  the forecast schedule, must have `known_at` strictly before origin.
  Fine-tuning reads the target and `known` features. It leaves out inputs that
  are only known in the past and names them in a warning.
- Keep at least twice the total forecast length in released history per
  series, including after any `max_history` limit. The forecast length
  including delays must fit the base checkpoint's prediction length.
- Saved fits reject histories ending before their last training date.
  The runner and prepared windows also check the scored origin against
  the fit origin. Keep the frame metadata and fit manifest intact.
  Check the original model's training sources
  separately for possible overlap with your evaluation period.
- Full Chronos-2 training uses Amazon's [Chronos2Pipeline.fit](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py)
  with AdamW and a linear schedule when every window is usable and both
  cross-learning and validation are off. In other cases, Falak
  samples eligible examples and trains the Chronos-2 network with the
  grouped quantile loss and constant schedule described above.
- Defaults are 10 steps, batch size 8, learning rate `1e-6`, seed 0 and
  CPU. The pinned
  [Chronos-2 Small](https://huggingface.co/autogluon/chronos-2-small)
  weights download on first use. Other supported Chronos-2 checkpoints
  are listed in [the model guide](chronos.md). Full training needs room
  for the base weights, a working copy, gradients and optimizer state.
  Use `device="cuda"` with a compatible PyTorch build. Keep each process
  on one device. The trainer uses process-wide random streams, so isolate
  concurrent training jobs in separate processes.
