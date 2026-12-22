# Fine-tune a forecasting checkpoint

Train the output layers or the full network and compare its forecasts
with the original checkpoint on later dates. Weights are shared across
series. By default, each example uses one series' target history.
Toto 1, Toto 2 and TiRex 2 can also learn from all series together.

## Compare a fit against unseen weeks

From a checkout, run `python -m pip install "falak-ml[patchtstfm]"`. Use a
daily CSV with `unique_id`, `ds`, `y` and optionally `available_at`.
Allow enough history before the final four weeks to fit the model and compute
the weekly baseline. The first call downloads the pinned IBM weights.

```python
from falak_ml.forecast import (
    finetune_patchtstfm,
    finetuned_model,
    finetuned_quantiles,
    patchtstfm_model,
    prepare,
    run,
    seasonal,
)

data = "daily.csv"
plan = prepare(data)
fit = finetune_patchtstfm(
    data,
    "fits/first",
    horizon=7,
    origin=plan.dates[-28],
    steps=20,
    batch_size=4,
    seed=17,
)
result = run(
    data,
    {
        "weekly": seasonal(7),
        "original": patchtstfm_model(),
        "fitted": finetuned_model(fit),
    },
    horizon=7,
    step=7,
    windows=4,
)
print(result.leaderboard)
print(result.future)

history, future = plan.window(plan.next_date, 7)
predict = finetuned_quantiles(fit, quantiles=(0.1, 0.5, 0.9))
bands = predict(history, future, freq=plan.freq)
print(bands[bands.ds >= plan.next_date])
```

The first forecast origin is the first day of the held-out four weeks.
Only observations released strictly before that origin enter the fit.
If a report arrives late, training includes the gap before the seven scored
days. The direct quantile call also returns these intermediate dates, so
the last line selects the coming week. Use `run` for the scored dates.

Set `time_limit=60` to stop training after about a minute, even if `steps`
allows more updates. The first update always runs. `losses` in the fit's
`falak_fit.json` has one entry per update.

## Choose a trainer

All trainers share the arguments above. Install the matching extra, then
swap out the trainer and its comparison model. Follow the model links for
checkpoint sources, terms, supported quantiles and inference limits.
Chronos models have their own trainer, [`finetune_chronos`](adapt.md).

| Trainer | Extra | Default layers and training objective |
| --- | --- | --- |
| [`finetune_patchtstfm`](patchtstfm.md) | `patchtstfm` | Output projection, pinball loss with inverse hyperbolic sine |
| [`finetune_t0`](t0.md) | `t0` | Decoder, pinball loss over the model's quantile grid |
| [`finetune_timesfm`](timesfm.md) | `timesfm` | TimesFM 2.5 output projections, pinball loss |
| [`finetune_timesfm3`](timesfm3.md) | `timesfm3` | Output head, pinball loss on raw quantiles. Requires a local path and research license acknowledgment |
| [`finetune_tirex`](tirex.md) | `tirex` | Original TiRex output patch projection, pinball loss across one or more patches. Requires a local path and license acknowledgment |
| [`finetune_tirex2`](tirex.md) | `tirex2` | Future patch projection, pinball loss |
| [`finetune_toto`](toto.md) | `toto` | Toto 2 output head, pinball loss at nine deciles with inverse hyperbolic sine |
| [`finetune_toto1`](toto1.md) | `toto1` | Mixture parameters, negative log likelihood with completed training patches as context |

Every pinball loss counts errors in units of the spread of the example's own
history. A series recorded in cents therefore teaches the same as one in
dollars, and the series with the largest values does not decide the fit. T0
itself reads a series with a spread below about 1 differently, so rescale such
a series first. The inverse hyperbolic sine makes far-off values count less.

By default, `scope="head"` freezes the backbone and updates the layers in
the table. All eight trainers also accept `scope="full"` to train the
backbone along with those layers. Full training needs memory for gradients
and Adam state throughout the model. Start with a small batch and a lower
learning rate, then compare the two fits on the same held-out dates.

```python
full = finetune_patchtstfm(
    data,
    "fits/full",
    horizon=7,
    origin=plan.dates[-28],
    scope="full",
    learning_rate=1e-5,
    batch_size=1,
    steps=20,
    seed=17,
)
```

To choose the layers yourself, pass name patterns as `scope`. For T0,
`scope={"unfreeze": ["decoder.*"]}` trains the same layers as `"head"`, and
`scope={"freeze": ["*.bias"]}` trains everything except the biases. The names
are those of the tensors in a fit's `weights/model.safetensors`. A pattern
that matches nothing stops with an error.

```python
from safetensors import safe_open

with safe_open("fits/full/weights/model.safetensors", "np") as file:
    print(list(file.keys()))
```

Set `context_length` to cap the sampled history per example (default 256)
and `max_history` to limit the full training pool. T0 and Toto 2 need at least
one complete context patch. Toto 2 accepts up to 768 steps per training
forecast, including the release gap. For TimesFM and TiRex 2 the horizon
including any release gap must fit in one direct forecast. PatchTST-FM
must have room for history after allocating forecast slots.

The defaults draw eight historical windows with replacement for each of
ten Adam steps at `learning_rate=1e-4`, or `1e-5` for T0. The seed controls
sampling. Use `device="cuda"` with a CUDA-enabled PyTorch build and sufficient
memory, or keep the CPU default. Only Toto 1 and Chronos-T5 use `num_samples`
and `seed` on `finetuned_quantiles`. Evaluate the fitted model on a held-out
period before using it. The training losses are measured on different sampled
windows.

## Expect small gains

Fine-tuning can make a forecast worse. We trained on 24 hourly, 32 daily and
32 weekly M4 series and on 12 made-up stores, with three seeds each, and scored
the dates after the training period. The table shows the change in error (MASE)
against the original weights.

| Fit | Hourly | Daily | Weekly | Stores |
| --- | --- | --- | --- | --- |
| TiRex 2, defaults | -2.0% | 0.0% | +0.4% | -0.2% |
| T0, defaults | +1.6% | -0.5% | -1.6% | -0.2% |
| Toto 2, defaults | +0.2% | -0.1% | -0.3% | 0.0% |
| Toto 2, `steps=100` | +3.5% | -0.7% | -1.2% | -0.3% |

- Compare the fit with the original weights on your own later dates before you
  use it, as in the first example.
- Set `validation_windows=2` to return the original weights unless an update
  scores better on held-out windows. In twelve fits of T0 and TiRex 2 it kept
  them every time, which avoided the losses but also the gains.
- Raise the rate of T0 with care. At `learning_rate=1e-4` its error rose by 41%
  on the hourly series.
- Low-rank updates need a higher rate and more steps, such as
  `learning_rate=1e-3` and `steps=100`. That changed the error of Toto 2 by
  -5.0% on daily and +0.5% on weekly data, and `1e-4` changed almost nothing.

## Fit low-rank updates

All eight trainers accept `lora_rank` with either scope. For example, this
fit can change the backbone while keeping the optimizer state small.

```python
low_rank = finetune_patchtstfm(
    data,
    "fits/low-rank",
    horizon=7,
    origin=plan.dates[-28],
    scope="full",
    lora_rank=2,
    batch_size=1,
    steps=20,
    seed=17,
)
```

Falak freezes the checkpoint and learns two small matrices per eligible
weight. A matrix with `m` rows and `n` columns qualifies when
`lora_rank * (m + n) < m * n`. Lower the rank if no matrix qualifies.
Biases and normalization vectors stay frozen. Check `trainable_parameters`
in `falak_fit.json` for the exact count. The forward pass still uses dense
weights and needs room for activations.

The saved checkpoint includes the merged updates. Load it with
`finetuned_model` or give its `weights` directory to the ordinary model
loader. A second fit with `lora_rank` starts fresh factors from those merged
weights. Omit `lora_rank` to train the selected layers directly.

We checked the published Datadog Toto 2.0 4M weights on CPU with two
synthetic daily series, a seven-day horizon and two rank-two updates.
The joint head fit trained 6,272 parameters. A joint full-scope fit with
a scheduled promotion trained 44,544. The largest absolute changes from
the original predictions were 0.000244 and 0.001755 respectively. Both
ordinary checkpoint reloads matched the fitted forecasts exactly. Under
the same schedule, a head fit on Google's TimesFM 2.5 200M checkpoint
trained 66,560 parameters, changed forecasts by up to 0.006226 and
matched the ordinary reload exactly. These checks test the saved weights.
Use held-out forecasts to measure any effect on accuracy.

## Train related series together

Pass `joint=True` to `finetune_toto`, `finetune_toto1` or `finetune_tirex2`
for aligned series that share information. Each sampled window includes all the
series at the same dates. During training and prediction, attention
layers can use other series' histories. A batch of two windows from a
panel of ten series contains twenty histories, so start with small batches.

```python
from falak_ml.forecast import finetune_toto1, finetuned_model, prepare

data = "daily.csv"
plan = prepare(data, freq="D")
origin = plan.dates[-14]
fit = finetune_toto1(
    data, "fits/joint", origin=origin, horizon=7, joint=True,
    batch_size=2, steps=10,
)
predict = finetuned_model(fit)
print(predict(*plan.window(origin, 7), freq="D"))
```

Both point and quantile loaders restore joint mode automatically. Keep
the same series IDs for every forecast and use `joint=True` again when
continuing the fit. Compare independent and joint fits on later dates to
check whether related histories help.

## Train with missing targets and different first dates

Series can start on different dates. A missing target can be a blank `y` or
an absent row. Training only uses windows with an observed target at every
step. A series with a short history gets a shorter context than the others.
A series with gaps gets the longest context that fits between two of them.
Few windows are that long, so training repeats them. A lower `context_length`
trains on more windows.
A series without any complete window before `origin` is left out with a
warning. Training stops with an error if no series has one.

```python
from falak_ml.forecast import Predictor, finetune_t0, finetuned_model

fit = finetune_t0("daily.csv", "fits/gaps", horizon=7)
predictor = Predictor(horizon=7, max_gap=3)
predictor.fit_single("daily.csv", finetuned_model(fit))
print(predictor.predict())
```

The forecast itself needs a value at every step. Here `max_gap=3` repeats the
last observed value over gaps of up to three days. See
[missing observations](calendar-gaps.md) for the other choices. Chronos can
also learn from windows with gaps, so prefer
[`finetune_chronos`](adapt.md) if most windows have one.

With `joint=True` a window needs observed targets from all series, so a
series without any target stops the fit. With `validation_windows`, at least
half of the series need a complete window at each held-out date. A series
with a gap shortly before that date is scored on the days after the gap.

## Include scheduled features in a TiRex 2 or Toto 2 fit

Use `known` to train with numeric inputs such as published prices and
planned promotions. In the daily CSV, include a `known_at` column giving
the time when all features in that row became available. Supply their
values through the last forecast date. Keep the feature names and order
when forecasting or continuing a fit. For [Toto 2](toto.md), substitute
`finetune_toto` below.

```python
from falak_ml.forecast import finetune_tirex2, finetuned_model, prepare

known = ("price", "promotion")
plan = prepare("daily.csv", freq="D", known=known)
origin = plan.dates[-14]
fit = finetune_tirex2(
    "daily.csv", "fits/prices", known=known, origin=origin,
    horizon=7, joint=True, batch_size=2, steps=10,
)
predict = finetuned_model(fit)
print(predict(*plan.window(origin, 7), freq="D"))
```

Each sampled window has its own historical forecast origin. All trainers
require the input targets to have been released before that date. When
training with scheduled features, the features through the last prediction
must also have been known before that date. A reporting gap moves the origin
forward by the gap, just as it does for scoring. With `joint=True` every
series must pass at the same origin. Training stops with an error if the
publication times leave a series without a usable window.

## Select weights on earlier forecast windows

Pass `validation_windows=2, patience=3, min_delta=0.001` to any trainer on
this page to select a checkpoint inside the training period. Keep the final
forecast dates separate for comparing models.

Falak reserves the two latest nonoverlapping forecast windows that pass
publication checks for **every** series. The optimizer only samples labels
before the first reserved window. Each validation forecast uses the history
available at its own origin. If labels arrive late, each window includes the
delay as well as the requested horizon. A continuation requires fresh
validation dates after the previous fit's history.

The trainer scores the original weights and then about ten times during the
fit, using the same objective as training. With `patience` it scores at least
once every `patience` updates. It stops after three updates without a
cumulative improvement greater than 0.001 since patience last reset. Omit
`patience` and `min_delta` to run every update. Either way, the export
restores the lowest validation loss, including the original weights if no
update improved them. Selection needs a CPU copy of the trainable parameters
and extra forward passes.

In `falak_fit.json`, `losses` records the updates actually performed and
`steps` is the requested limit. The `validation` object lists forecast
origins, first and last label dates, the scored `steps` starting at zero, one
loss for each and the exported `best_step`. Without validation, the trainer uses all eligible
history and saves the final weights.

## Save, reload and continue

Choose a new output directory for each fit. The returned path contains
`falak_fit.json` with the dates, source, scope, schedule and loss trace, plus a
`weights` directory with configuration and full safetensors weights.
Budget space for a complete copy of the model. Retain the metadata with
the weights and follow the source checkpoint's redistribution terms.

```python
from pathlib import Path
from falak_ml.forecast import finetune_patchtstfm, finetuned_model

first = Path("fits/first")
predict = finetuned_model(first)
latest = finetune_patchtstfm(
    "daily.csv",
    "fits/latest",
    checkpoint=first,
    horizon=7,
    steps=5,
)
```

A continuation starts a fresh optimizer from the saved weights. Set
`scope` for each call, including when continuing a full fit. Omitting
`origin` selects the next panel date, which is appropriate for forecasting
after the file ends. The loaders reject an earlier forecast origin, an
earlier history cutoff or a different frequency. Use a fresh base checkpoint
for earlier backtests. A raw provider checkpoint has no Falak cutoff record,
so check the training dates of any external weights you supply.

`finetuned_model` and `finetuned_quantiles` also open the output of
`finetune_chronos`. They use its features and its `cross_learning` setting
as in training. Continue such a fit with `finetune_chronos`.

## Adapt original TiRex offline

Review the [weight license and checkpoint instructions](tirex.md#use-the-original-tirex)
before use. Place the pinned `model.ckpt` in `models/tirex` and prepare an
aligned daily CSV with `unique_id`, `ds`, `y` and optional `available_at`.
The example uses the whole released history for training and forecasts
the next week. Use a new output directory.

```python
from pathlib import Path

from falak_ml.forecast import finetune_tirex, finetuned_quantiles, prepare

panel = prepare("daily.csv", freq="D")
history, future = panel.window(panel.next_date, 7)
fit = finetune_tirex(
    "daily.csv",
    "fits/tirex",
    checkpoint=Path("models/tirex"),
    acknowledge_license=True,
    horizon=7,
    steps=10,
)
predict = finetuned_quantiles(fit, quantiles=(0.1, 0.5, 0.9))
print(predict(history, future, freq="D"))
```

Training verifies the checkpoint digest before reading the tensors. For
a different original checkpoint, pass its independently verified `sha256`.
To continue from a Falak fit, use `checkpoint=fit`, acknowledge the terms
again and omit `sha256`. The recurrent layers stay frozen by default.
Each example uses one series without covariates. Longer forecasts use the provider's
masked patches, with a guard against losing all observed context.
