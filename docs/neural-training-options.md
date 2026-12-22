# Train a neural model with your own PyTorch components

Use `TrainingOptions` to change the optimizer, learning rate scheduler or
point loss for one call to `fit`, `fit_from_dataset` or `fine_tune`.
Install [the neural dependencies](neural.md) and run this from the project
root. The example trains a GRU with momentum, halves the learning rate after
each epoch and holds out two seven-day blocks for model selection.

```python
from functools import partial

import torch

from falak_ml import forecast

data = "examples/daily.csv"
options = forecast.TrainingOptions(
    optimizer=partial(torch.optim.SGD, momentum=0.7),
    scheduler=partial(torch.optim.lr_scheduler.StepLR, step_size=1, gamma=0.5),
    loss=torch.nn.L1Loss(reduction="none"),
)
recipe = forecast.neural(
    "gru", context=14, block_size=7, epochs=4,
    validation_windows=2, learning_rate=0.01,
)
model = recipe.fit(data, training_options=options)
print(model.training.learning_rates)
print(model.predict(data, horizon=7))
```

The four rates are `0.01`, `0.005`, `0.0025` and `0.00125`. The returned
network uses the epoch with the lowest validation MAE. Try
`torch.nn.SmoothL1Loss(beta=0.3, reduction="none")` to reduce the influence
of small errors on the training gradient. The validation metric stays in the
original target units.

## Choose components independently

* **Optimizer.** Leave the recipe's optimizer at its default. Falak calls
  `factory(parameters, lr=learning_rate, weight_decay=weight_decay)` for
  each fit. Return a fresh PyTorch optimizer with one group containing all
  parameters and the requested learning rate. Closure-based optimizers such
  as LBFGS are unsupported.
* **Scheduler.** Leave `lr_schedule=None`. Supply a factory taking the new
  optimizer and returning a PyTorch `LRScheduler`. It steps once between
  epochs, or [after every update](#change-the-learning-rate-after-every-update)
  with `scheduler_interval="step"`. To respond to validation error, pass
  `partial(torch.optim.lr_scheduler.ReduceLROnPlateau, mode="min", patience=1)`
  and set `validation_windows` above zero. Falak passes the latest held-out
  MAE to that scheduler. Other schedulers receive `step()` without arguments.
* **Loss.** Use a point model with `loss=None` and `likelihood=None`.
  The callable receives normalized predictions and targets with shape
  `(batch, block_size)`. Return a differentiable, finite floating tensor
  with the same shape and device. Falak then applies observation and
  lead weights and reduces the loss. A loss module is copied to the training
  device and must have no trainable parameters. Probabilistic heads retain
  their native objectives and can use custom optimizers and schedulers.

## Change the learning rate after every update

Some schedules, such as a warm-up or one cycle, change the rate within an
epoch. Set `scheduler_interval="step"` for them. Falak then calls `step()`
after every update of the weights. Such schedules need the number of updates
in the whole fit, which follows from the number of training windows.

```python
import math
from functools import partial

import torch

from falak_ml import forecast

recipe = forecast.neural(
    "gru", context=14, block_size=7, epochs=4, batch_size=16,
    learning_rate=0.001,
)
windows = recipe.training_dataset("examples/daily.csv")
updates = math.ceil(len(windows) / recipe.batch_size) * recipe.epochs
options = forecast.TrainingOptions(
    scheduler=partial(
        torch.optim.lr_scheduler.OneCycleLR, max_lr=0.01, total_steps=updates,
    ),
    scheduler_interval="step",
)
model = recipe.fit_from_dataset(windows, training_options=options)
print(updates, model.training.learning_rates)
```

The report shows the rate at the start of each epoch. With
`accumulate_grad_batches`, divide the windows by the product of both sizes.
With `max_batches_per_epoch`, count only the batches that are used.

## Save or continue training

Use `model.save(path)` or pass `best_checkpoint=path` during
validation. Load with `forecast.load_neural(path)` for inference. The archive
contains the base recipe and learned weights. Training callables run in your
process and stay out of saved files. Keep your options alongside your training
script and pass them again to `fine_tune` to start a new optimizer from
these weights. Omitting them uses the base recipe.

To continue an interrupted fit, pass `checkpoint=path` and `resume="auto"`
as with the [built-in controls](neural-training.md#run-the-same-script-again-after-an-interruption),
and repeat the same options. The next example trains two epochs, then two more.

```python
from dataclasses import replace
from functools import partial

import torch

from falak_ml import forecast

options = forecast.TrainingOptions(
    optimizer=partial(torch.optim.SGD, momentum=0.7),
    scheduler=partial(torch.optim.lr_scheduler.StepLR, step_size=1, gamma=0.5),
)
recipe = forecast.neural("gru", context=14, block_size=7, epochs=4)
settings = dict(
    training_options=options, checkpoint="custom.npz", resume="auto",
)
replace(recipe, epochs=2).fit("examples/daily.csv", **settings)
model = recipe.fit("examples/daily.csv", **settings)
print(model.training.learning_rates)
```

The result equals that of one fit over four epochs. The file holds what
`state_dict()` returns as arrays, numbers and text. It contains no Python code
and no pickles, so opening it runs nothing. If your own optimizer or scheduler
keeps other objects in its state, Falak says so after the first update.

On a resumed fit Falak compares the names and settings of your components with
those in the file and names what changed. That includes numbers and text that
you set with `partial`, also in a function for `LambdaLR`. Falak can't look
into the code of your own functions, so keep it the same.
