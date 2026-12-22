# Train one neural model across CPU processes

Use `TrainingOptions(distributed=True)` to divide the windows in each minibatch
among CPU workers. All workers update the same model. This is useful when the
forward and backward passes dominate training time. Each worker can load
a panel into memory or read windows from an external store. For small jobs,
use a single process to avoid the cost of exchanging gradients.

Run `python -m pip install "falak-ml[forecast]"` and a PyTorch build with
Gloo. Save the following as `train.py` and run
`torchrun --standalone --nproc-per-node=2 train.py` in a fresh directory.

```python
from datetime import timedelta

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

from falak_ml import forecast

torch.set_num_threads(1)
dist.init_process_group("gloo", timeout=timedelta(minutes=2))
try:
    panel = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2025", periods=26),
            "y": np.sin(np.arange(26) / 4),
        }
    )
    recipe = forecast.neural(
        "dlinear",
        context=6,
        block_size=2,
        epochs=2,
        batch_size=4,
        accumulate_grad_batches=2,
        validation_windows=1,
        seed=72,
    )
    options = forecast.TrainingOptions(distributed=True)
    fitted = recipe.fit(panel, training_options=options)
    if dist.get_rank() == 0:
        fitted.save("forecast.npz")
        print(fitted.predict(panel, horizon=2))
finally:
    dist.destroy_process_group()
```

Each worker gets the full history with identical rows, releases, covariates
and weights. Every worker must enter each fit in the same order with the same
recipe, seed, CPU environment and distributed option. This also works with
`fit_from_dataset` and `fine_tune`. Build the same dataset or load the same
parent weights on every worker. Use only one worker to write the fitted archive.
Ordinary single-process inference works with that archive.

## Read windows on demand

For data stored outside memory, give each process its own reader for the
same immutable snapshot. To try this on the example panel, replace the
`fitted = recipe.fit(...)` line inside the `try` block with the following.

```python
def read(key, start, stop):
    return panel.loc[panel["unique_id"] == key].iloc[start:stop]


train = forecast.series_windows(recipe, {"a": 24}, read)
fitted = forecast.fit_from_store(
    recipe, train, validation=[panel.iloc[-8:]], training_options=options
)
```

The first 24 days supply training windows. The final eight rows supply six
days of context and two validation targets. Every worker scans all windows
once to check data consistency and build its local index. During training
it loads only its assigned windows, then scores the full validation set.
Allow time for the initial scan when setting the process group timeout.
See the [SQLite example](neural-store.md) for range queries, categorical
features and target weights.

## Resume training

To save progress after each epoch, replace the `fitted = recipe.fit(...)`
line in the first example with the following. This run saves one epoch,
then resumes to finish the original two-epoch budget.

```python
from dataclasses import replace

state = "training.npz"
first = replace(recipe, epochs=1)
first.fit(panel, training_options=options, checkpoint=state)
fitted = recipe.fit(
    panel,
    training_options=options,
    checkpoint=state,
    resume=True,
    best_checkpoint="best.npz",
)
```

Use a shared directory and start with fresh file names. Rank zero writes
the recovery file and, when requested, the best validation model. Every
worker reads the checkpoint on resume. Falak checks that workers recovered
the same model, optimizer, shuffle state and epoch history before the next
update. When using local copies, distribute the latest rank-zero file
before each restart. With `resume="auto"` one script can start the fit and
continue it, and it keeps its `best_checkpoint` path.

The recovery format also works with `fit_from_store` and single-worker
training. Keep the data, releases, weights and recipe unchanged except for
the device or total epoch budget. Changing worker count can change rounding.
For inference, load the selected model with
`forecast.load_neural("best.npz")`.

## Track progress and stop on validation error

With `validation_windows=1`, Falak holds out the last two target dates
of this series. Replace the fit line in the first example to log each epoch
and stop once validation MAE reaches 0.25 in the original units.

```python
def progress(event):
    print(event.epoch, event.train_loss, event.validation_mae, flush=True)


fitted = recipe.fit(
    panel,
    training_options=options,
    callbacks=[progress, forecast.StopAtMAE(0.25)],
)
```

Only rank zero calls the observers. It sees the global loss, training
window count and validation error. Returning `False` stops every worker
after that epoch. A failing callback aborts the fit on all workers. Avoid
calling group operations inside a callback because other workers wait
for the decision. On resume, observers receive only new epochs.

## How updates work

Here 17 training windows produce groups of 8, 8 and 1. The global minibatch
size is four and two minibatches contribute to each full update. Within each
minibatch workers take alternating windows. The last update uses the one
remaining window on rank zero. Rank one contributes a zero gradient and
participates in the reduction. Falak sums gradients weighted by the fraction
of windows per worker before clipping and optimization. Every worker evaluates
the complete chronological validation split for early stopping.

Falak checks training inputs, split and weight agreement at synchronization
points. Ordinary worker exceptions interrupt the fit across ranks. A process
that never enters the fit, exits abruptly or loses connectivity can still
leave its peers waiting for the process group timeout. Set it above the
longest expected computation between synchronizations.

Use at least two workers, the default Gloo group, CPU, built-in modules and
zero dropout. Distributed fits exclude custom optimizers, schedulers and
losses. Keep worker count, versions and thread settings fixed for
reproducibility. Changes in
floating-point reduction order can slightly affect results compared with a
single worker.
