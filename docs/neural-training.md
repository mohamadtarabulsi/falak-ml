# Adjust the learning rate and pause neural training

Use [the neural setup](neural.md) to install PyTorch. This example fits a
GRU to daily sales and holds back four one-week blocks for validation. It
saves each complete epoch, prints the losses and pauses after epoch three.

```python
from falak_ml import forecast
from falak_ml.forecast.neural_training import Epoch


def progress(event: Epoch):
    print(event.epoch, event.learning_rate, event.train_loss,
          event.validation_mae, event.best_epoch)
    return event.epoch < 3


data = "examples/daily.csv"
recipe = forecast.neural(
    "gru", context=21, block_size=7, epochs=20, validation_windows=4,
    learning_rate=0.003, lr_schedule="plateau", lr_period=2,
    lr_factor=0.5, min_lr=0.0001, min_delta=0.1, patience=6,
)
path = "sales-progress.npz"
first = recipe.fit(data, checkpoint=path, callbacks=[progress])
events = []
model = recipe.fit(data, checkpoint=path, resume=True, callbacks=[events.append])
print(model.training.learning_rates, model.training.train_loss)
print(model.training.best_epoch, model.training.validation_mae)
model.save("sales-selected.npz")
```

The second call starts at epoch four. Its callback sees only new epochs.
The final report covers both calls. The same settings work with
`forecast.joint_neural` for aligned series and with `forecast.neural` for
one series or a shared model over series of different lengths.

## Stop at a target and keep a forecast-ready model

Choose a target before training. For example, suppose an average error of
six units is acceptable on the next two weeks of sales. Reserve those
weeks for validation and leave a further week for testing.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from falak_ml import forecast

sales = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
test_start = sales.ds.max() - pd.Timedelta(6, "D")
validation_start = test_start - pd.Timedelta(14, "D")
history = sales[sales.ds < test_start]
train = history[history.ds < validation_start]
validation = history[history.ds >= validation_start]

recipe = forecast.neural(
    "gru", context=14, block_size=7, epochs=8, validation_windows=2,
)
events = []
with TemporaryDirectory() as folder:
    best = Path(folder) / "best.npz"
    fitted = recipe.fit(
        train,
        validation_data=validation,
        checkpoint=Path(folder) / "latest.npz",
        best_checkpoint=best,
        callbacks=[forecast.StopAtMAE(6), events.append],
    )
    selected = forecast.load_neural(best)

for event in events:
    print(event.epoch, event.epochs_planned, event.train_windows,
          event.minibatches, event.best_validation_mae, event.stale_epochs)
predictions = selected.predict(history, horizon=7)
print(predictions)
```

`StopAtMAE` stops at the first epoch whose validation MAE meets or beats the
threshold. A resumed fit that has reached it trains no further. Both this callback and `best_checkpoint` require
positive `validation_windows`. Only training windows update the weights.
The [chronological split and release rules](neural-weights.md) also apply
when validation has separate target weights. The selected model uses the
validation labels for epoch selection. Evaluate it on the later test week.

For `neural().fit`, `fit_from_dataset` and `fine_tune`, choose a new
`best_checkpoint` path on a local filesystem that supports hard links
and atomic replacement. The first completed validation epoch publishes
an inference archive. Every strictly lower MAE replaces it, including
small gains below `min_delta`. Callbacks can load it immediately. It
contains the same weights and release cutoff as saving the selected
model, without optimizer state or training logs. Keep a separate
`checkpoint` for recovery. A resumed fit replaces the `best_checkpoint` file
that it wrote before. It starts by publishing the best epoch so far. A file
from another fit stays untouched and Falak stops with an error.

## Stop after a fixed time

Set `time_limit` to the number of seconds that training may take. Then choose
more epochs than you expect to need.

```python
from falak_ml import forecast

recipe = forecast.neural(
    "gru", context=14, block_size=7, epochs=500, validation_windows=2,
)
model = recipe.fit("examples/daily.csv", time_limit=5)
print(model.training.epochs_run, model.training.stopped_by)
```

Falak checks the clock before each update of the weights. When the time is up
it drops the unfinished epoch and returns the best complete epoch, or the last
complete one without validation. The first epoch always finishes, so that there
is a model to return. If one epoch takes too long, set `max_batches_per_epoch`
as well. A continued fit loses its unfinished epoch too, so leave enough time
for at least one. Preparing the data, the update in progress and a validation
come on top of the limit.

`fit`, `fit_from_dataset`, `fine_tune`, `fit_from_store` and joint models
accept the limit. With a `checkpoint` you can continue later. Each call has its
own limit, and several limited calls give the same model as one long fit. On
several devices or processes the clock of the first one decides for all.

`training.stopped_by` names the rule that ended training: `"time_limit"`,
`"patience"`, `"callback"` or `None` after the last planned epoch.

## Fit a larger effective batch

When only eight windows fit comfortably in memory, accumulate four
minibatches to update the weights using up to 32 windows at once.

```python
from falak_ml import forecast

recipe = forecast.neural(
    "gru", context=14, block_size=3, epochs=3,
    batch_size=8, accumulate_grad_batches=4,
    max_batches_per_epoch=10, gradient_clip=0.5,
)
model = recipe.fit("examples/daily.csv")
print(model.training.train_loss)
```

With 80 eligible windows, this example takes three optimizer steps per
epoch using 32, 32 and 16 windows. The cap counts minibatches before
grouping. Each step averages gradients across its actual window count,
preserves any observation weights and clips the combined gradient once.
A short group is used immediately at the end of the epoch. Random dropout
and rounding can make the results differ slightly from a single larger
batch. Compare validation scores after changing the update frequency.

The same option works with `forecast.joint_neural`. Both recipes default
to one minibatch per step. Saved recipes retain this setting for fine
tuning. Keep the setting unchanged when resuming a checkpoint.

## Choose a schedule

The rate is constant throughout an epoch. Epoch one always uses
`learning_rate`. The table starts at 0.01, sets `lr_period=2` and
`min_lr=0.001`, and uses the default `lr_factor=0.5`.

| `lr_schedule` | When the rate changes | First five rates |
| --- | --- | --- |
| `None` | Fixed rate. Omit the optional schedule settings. | 0.01, 0.01, 0.01, 0.01, 0.01 |
| `"step"` | Multiply by `lr_factor` after every `lr_period` epochs. | 0.01, 0.01, 0.005, 0.005, 0.0025 |
| `"cosine"` | Follow a half cosine over `lr_period` epochs, then stay at the floor. | 0.01, 0.0055, 0.001, 0.001, 0.001 |
| `"plateau"` | Multiply after every `lr_period` consecutive epochs without enough improvement. This row assumes flat MAE. | 0.01, 0.01, 0.01, 0.005, 0.005 |

A plateau needs `validation_windows > 0`. The first score establishes a
reference. A drop in validation MAE greater than `min_delta` resets the
counter and updates the reference. The lowest observed MAE still selects
the weights, even if the gain was small. Set `patience` above `lr_period`
to give the lower rate a chance before early stopping. `min_lr` defaults
to zero. Choose a positive floor to keep updating weights after a cosine
decay. Extending the total epoch budget leaves the schedule unchanged.

## When training diverges

A learning rate that is far too high makes the loss infinite. Falak then stops
with an error that names the epoch and the rate, for example `Training diverged
in epoch 1. Lower learning_rate, which was 1000 in this epoch.` Try a rate ten
times lower, or [test a range of rates](learning-rate.md) first. If the loss is
not finite before the first update, the message says so. Then the inputs or
the loss are at fault, and a lower rate would not help.

## Interpret the events

- `epochs_planned` includes already completed epochs on resumption.
  `train_windows` and `minibatches` count only work in the latest epoch,
  before gradient accumulation and after applying any batch limit.
- `best_validation_mae` tracks the lowest error so far. `stale_epochs`
  counts epochs without a gain exceeding `min_delta`. With validation
  disabled these fields are `None` and zero.
- `train_loss` averages the minibatch objectives, weighted by the number of
  training windows in each batch. Its units depend on the loss and scaling.
- `validation_mae` is the held-out mean absolute error in target units.
  With validation off, this value is `None` and `best_epoch` is the current
  epoch. Use a separate backtest to assess the selected model.
- Callbacks run in the supplied order after each completed epoch and any
  checkpoint write. Returning `None` or `True` continues. Returning `False`
  requests a stop after all callbacks have seen the event. An exception
  propagates immediately. Callbacks receive immutable measurements and
  are never serialized.
- `learning_rate` is the step size at the start of the epoch, and
  `learning_rates` lists that of each update of the weights.
- `event.weights()` returns copies of the current weights as NumPy arrays by
  parameter name. They are the [averages](neural.md) that forecasts use, so
  those of the best epoch equal the saved model's. Call it inside the
  callback. Later the weights have changed, and the event reports an error
  instead of values from another epoch.

The next example logs the largest weight of each epoch.

```python
from falak_ml import forecast


def largest(event):
    size = max(abs(values).max() for values in event.weights().values())
    print(event.epoch, event.learning_rates[-1], size)


recipe = forecast.neural("gru", context=14, block_size=7, epochs=3)
recipe.fit("examples/daily.csv", callbacks=[largest])
```

## Run the same script again after an interruption

With `resume="auto"` one script covers the first start and every restart. It
begins a new fit if the checkpoint doesn't exist and continues the fit if it
does. Use it for jobs that a scheduler may stop at any time.

```python
from falak_ml import forecast

recipe = forecast.neural(
    "gru", context=14, block_size=7, epochs=3, validation_windows=2,
)
for start in range(2):  # As if a scheduler started the script twice.
    model = recipe.fit(
        "examples/daily.csv", checkpoint="nightly-last.npz",
        best_checkpoint="nightly-best.npz", resume="auto",
    )
    print(model.training.epochs_run)
```

The first start trains three epochs. The second finds them in the checkpoint,
trains nothing and returns the same model. A fit that stopped by `patience` or
`StopAtMAE` stays finished too. If your own callback ended the fit, a restart
goes on training, since the file doesn't store the reason.

## Resume from the right state

Use a fresh checkpoint path in an existing folder for each fit. Falak checks
before training that it can write there. The file records the latest
optimizer, shuffle and model state alongside the best weights. A trained
forecaster uses the selected weights for inference. To resume, repeat
the original fit with the same data, releases, features, recipe and
checkpoint path. Set `resume=True`, which stops with an error if the file is
missing, or `resume="auto"`. You can change callbacks, increase the epoch
budget, change `patience`, `time_limit` or the device. A fit that stopped
early continues if you raise `patience` or leave it out. Falak recounts the
earlier scores under the new rule, so a larger `patience` gives the same
result as if you had chosen it from the start. Without a plateau schedule
`min_delta` can change as well.

If anything else differs, Falak refuses and names it, for example `Changed:
learning_rate (0.003 before, 0.02 now)` or `the data (604 rows to 2024-05-30
before, 608 rows to 2024-05-31 now)`.

Older checkpoints lack training losses, so their prior entries appear as
`None`. If a checkpoint also lacks [averaged weights](neural.md), the fit
ends with the weights of its last update. Use the same PyTorch version and
CPU for reproducible comparisons.

Falak writes each file under a neighboring name that ends in `.partial` and
renames it once it is complete. If the process is killed during a write, the
last complete file stays. Later fits with that path remove the torn one once
it is a minute old. The files get the usual permissions of new files, so a colleague can
read a checkpoint in a shared folder if your umask allows it.

For a new update with `fitted.fine_tune`, supply the schedule, validation
and callback options on that call. The update starts with a fresh optimizer
and a fixed rate by default. To resume it, call `fine_tune` again on the
same original parent with the update checkpoint. Falak checks the parent
weights and release cutoff before restoring the optimizer. A model saved
with `model.save` is an inference artifact. Resume from the training file.

See [custom PyTorch components](neural-training-options.md) to train with
your own optimizer, scheduler or point loss.
