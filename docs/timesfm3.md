# Forecast with TimesFM 3.0

Use Google's [PyTorch package](https://github.com/google-research/timesfm)
to forecast a panel together or each series separately. Install from a
checkout with `python -m pip install "falak-ml[timesfm3]"`.

## Check that you may use the weights

Google's [license](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE)
allows testing, evaluation and research that is not tied to commercial gain.
It forbids commercial and production use, also of the forecasts: you may not
base business decisions or work for clients on them. You may not pass on the
weights. If your use qualifies, set `acknowledge_license=True`.

For commercial use, take [TimesFM 2.5](timesfm.md), whose weights are under
the Apache License 2.0, or
[TimesFM 3 in BigQuery](https://cloud.google.com/bigquery/docs/timesfm-model#licensing).

## Compare median forecasts

Use a CSV with `unique_id`, `ds` and `y` on a shared daily calendar. This
example also reads a promotion flag available for every historical and future
date, and `known_at`, the time at which each promotion was scheduled. Include
a row for each of the next seven days with `y` left blank. Only include
promotions already scheduled at the forecast origin.

```python
from falak_ml.forecast import run, seasonal, timesfm3_model

model = timesfm3_model(acknowledge_license=True, joint=True)
result = run(
    "daily.csv",
    {"last_week": seasonal(7), "timesfm3": model},
    known=("promotion",),
    horizon=7,
    windows=4,
    select=False,
    ensemble=False,
)
print(result.leaderboard)
print(result.future)
```

With `joint=True`, the model sees all targets together with their known
covariates. For this checkpoint, one query can include up to 32 variates.
Ten series with two covariates each use 30. With the default `joint=False`,
each series and its own covariates get a separate query. Use `batch_size` to
control how many queries run together. The default device is CPU.
Set `device="cuda"` for an available CUDA device.

Name columns without future values in `past`, such as store visits. They
count as variates too. The model reads the latest 15,360 observations.

## Inspect the checkpoint's own quantiles

```python
from falak_ml.forecast import prepare, timesfm3_quantiles

panel = prepare("daily.csv", known=("promotion",))
origin = panel.next_date
history, future = panel.window(origin, horizon=7)
predict = timesfm3_quantiles(acknowledge_license=True, joint=True)
rows = predict(history, future, freq=panel.freq)
print(rows[rows.ds >= origin])
```

The default output gives the 10th, 50th and 90th percentiles in long form.
Choose any distinct deciles from 0.1 through 0.9 with `quantiles`. These are
direct model outputs. The runner computes its intervals from historical
errors. If releases lag observations, the dates before the origin cover that
gap and count toward the forecast horizon.

## Reproduce a forecast

The first call fetches `config.json` and `model.safetensors` from a
[pinned revision](https://huggingface.co/google/timesfm-3.0-pytorch/tree/297aa8f81ab7e152fa70c00de64e2da596d50572).
Pass a full commit hash as `revision` to select another revision, or a trusted
`pathlib.Path` as `checkpoint` for a local directory with the same files.
The license also applies to a local copy, so set `acknowledge_license=True`
there too. Reuse the callable to keep the model in memory. Record the
revision, device, forecast origin and series grouping with each comparison. A
historical split cannot rule out overlap with pretraining data.

## Train the output head on local history

Training needs a local copy of the checkpoint. The
[license](#check-that-you-may-use-the-weights) also covers the weights that
you train from it. Do not pass them on to anyone, and do not use them or
their forecasts commercially or in production. This example reserves the last
28 daily observations for four weekly forecasts.

```python
from pathlib import Path

from falak_ml.forecast import (
    finetune_timesfm3,
    finetuned_model,
    finetuned_quantiles,
    prepare,
    run,
    timesfm3_model,
)

data = "daily.csv"
base = Path("checkpoints/timesfm3")
panel = prepare(data)
fit = finetune_timesfm3(
    data,
    "fits/timesfm3",
    checkpoint=base,
    acknowledge_license=True,
    horizon=7,
    origin=panel.dates[-28],
    steps=10,
)
original = timesfm3_model(base, acknowledge_license=True)
result = run(
    data,
    {"base": original, "fitted": finetuned_model(fit)},
    horizon=7,
    windows=4,
    step=7,
    ensemble=False,
    select=False,
)
print(result.leaderboard)
history, future = panel.window(panel.next_date, 7)
print(finetuned_quantiles(fit)(history, future, freq=panel.freq))
```

The trainer never downloads weights. Each example contains one target
series and its released labels. The backbone stays fixed while Adam updates
the output head using pinball loss on the original quantile channels.
Training uses the same context cap, patch stitching and trend restoration
as provider inference. Quantile sorting happens only at prediction time.
For continuation and cutoff checks see the [fine-tuning guide](refine.md).
