# Train faster and in less memory

Start with the row that matches your data. We
[measured the times](#what-we-measured) on a computer with 4 processors and
15 GB of memory, without a GPU.

| Series | Start with | Time to fit |
| --- | --- | --- |
| One to a few dozen | [`falak-ml auto`](auto.md) | 30 s |
| About 1,000 | [`Predictor`](predictor.md) with `preset="medium_quality"` | 34 s |
| About 10,000 | The same | 2 min 20 s |
| About 100,000 | One pooled [LightGBM model](regression.md) | 43 s |
| More than fits in memory | [A database](neural-store.md) or [several computers](distributed-frame.md) | Not measured |

A [preset](predictor-quality.md) compares several models and mixes the best. One
model that you choose trains faster and needs less memory. Neither is always
more accurate, so compare both on your own data.

```python
import lightgbm
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(0)
days = pd.date_range("2025-01-01", periods=200)
history = pd.concat(
    pd.DataFrame({"unique_id": f"shop{i}", "ds": days, "y": rng.random(200)})
    for i in range(50)
)

# Compares a few models on past dates and keeps the best mix.
predictor = forecast.Predictor(horizon=14, freq="D")
predictor.fit(history, preset="fast", keep="blend")
assert len(predictor.predict()) == 50 * 14

# Trains one model that you chose. This is the cheapest way.
recipe = forecast.regression(lightgbm.LGBMRegressor(verbose=-1), lags=(1, 7, 14))
model = forecast.fit_regression(history, recipe, horizon=14, freq="D")
assert len(model.predict()) == 50 * 14
```

`keep="blend"` drops the models that got no weight, which saves memory. A
[training budget](training-budget.md) limits the rows of each model. In the
presets, forests stop at 100,000 rows and boosted trees at 1,000,000.

## Use all processors, or fewer

Models that are fitted to each series run side by side on all processors, and
so do slow candidates on small data. `fit_boosted_regression` uses all of them
once the table has a million cells (rows times columns). Below that, LightGBM
and XGBoost use one, which takes about a second. Their threads wait for each
other so often that a second busy program could make them many times slower.
For the same reason, `hist_boosting` and every other boosted model from
scikit-learn predict a table below that size on one thread.

To leave processors free, put the call inside
`with joblib.parallel_config(n_jobs=2):`. The forecasts stay the same.

## Use one GPU or several

GPUs are for neural networks, pretrained models and very large tree models.

| Model | One GPU | Every GPU of the computer |
| --- | --- | --- |
| [Neural network](neural.md) | `neural(..., device="cuda")` | `neural(..., devices="all")` |
| [Pretrained model](chronos.md) | `hub_model(..., device="cuda")` | `hub_model(..., devices="all")` |
| [Boosted trees](boosting.md) | `fit_boosted_regression(..., device="cuda")` | `fit_boosted_regression(..., devices="all")` |

`devices=2` takes two GPUs. `devices="all"` also works on a computer without a
GPU. It then warns you and uses the processor. `CUDA_VISIBLE_DEVICES` limits
which GPUs Falak ML can see.

- **Neural networks.** Each GPU gets its own process and an equal part of every
  batch, so the result matches one GPU with the same `batch_size`. Raise
  `batch_size` until each GPU is busy ([how to find a size](batch-size.md)).
- **Pretrained models.** Every GPU holds a copy of the model and forecasts a
  part of the series. This helps with many series and does nothing for one.
- **Boosted trees.** LightGBM and CatBoost can train one model on several GPUs.
  XGBoost uses one. The usual LightGBM package has no CUDA support, so install
  the one from conda-forge on Linux. Replace `xgboost-cpu` with `xgboost`. The
  CatBoost package includes GPU support on Linux and Windows. Falak ML tells
  you which part is missing.

If you start the processes yourself with `torchrun`, use
[`TrainingOptions(distributed=True)`](neural-gloo.md) instead.

**We had no computer with a GPU.** The split over devices was tested with two
and three processes on processors: the losses of all 20 networks match one
process to 6 digits. Speed on GPUs, memory on GPUs, and the GPU versions of
LightGBM, XGBoost and CatBoost are untested. Please report what you see.

## Train wide networks in 16 bits

`neural(..., mixed_precision=True)` computes the layers in bfloat16 and keeps
the weights in 32 bits. It pays only for wide networks, on a processor or GPU
that has instructions for bfloat16. Milliseconds per training step on a
processor with AMX:

| Network | 32 bits | 16 bits |
| --- | ---: | ---: |
| Transformer, 256 units | 193 | 114 |
| Temporal fusion transformer, 64 units | 107 | 79 |
| Temporal convolutions, 64 units | 28 | 20 |
| Transformer, 64 units | 31 | 66 |
| GRU, 64 units | 23 | 45 |

We also tried `torch.compile`. It made no network faster and added 2 to 17
seconds to each fit, so Falak ML does not use it. If a batch does not fit in
memory, halve `batch_size` and set `accumulate_grad_batches=2`.

## What we measured

Every case ran in its own process with nothing else running. The data is made
up: daily series with a weekly pattern (730, 365 and 100 days for 1,000, 10,000
and 100,000 series) and 50 hourly series of 20,000 hours. All forecasts reach 14
steps ahead.

One LightGBM model with 30 lags and 100 trees gives the same forecasts in every
library. The table shows the time to fit, the middle of three rounds, and the
memory that the fit adds. For Darts it includes building its series.

| Series | Falak ML | MLForecast 1.1.0 | Darts 0.48.1 |
| --- | ---: | ---: | ---: |
| 1,000 daily | 4.3 s, 291 MiB | 4.6 s, 521 MiB | 5.9 s, 325 MiB |
| 10,000 daily | 18.6 s, 1,071 MiB | 19.3 s, 2,324 MiB | 35.9 s, 1,439 MiB |
| 100,000 daily | 43.4 s, 2,426 MiB | 47.9 s, 5,236 MiB | 212.6 s, 3,699 MiB (one round) |
| 50 hourly | 5.6 s, 367 MiB | 5.9 s, 725 MiB | 5.9 s, 430 MiB |

Rounds differ by up to a third, so Falak ML and MLForecast are equally fast. The
others save and open this model faster, in 0.06 s instead of 0.3 s for 100,000
series.

`Predictor` with one validation date, in seconds. Memory is the most that all
its processes use, with the data. The error (MAE) of the LightGBM model above
was 8.25, 7.96, 7.93 and 9.55, so it beat both presets on the daily data.

| Series | Preset | Fit | Predict | Save | Open | Memory | Error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 daily | `fast` | 5.0 | 0.6 | 0.1 | 0.9 | 0.7 GiB | 9.58 |
| | `medium_quality` | 34 | 1.5 | 0.1 | 1.0 | 1.9 GiB | 8.35 |
| 10,000 daily | `fast` | 28 | 3.4 | 0.4 | 5.3 | 2.8 GiB | 9.42 |
| | `medium_quality` | 140 | 8.9 | 0.6 | 6.7 | 4.4 GiB | 8.09 |
| 100,000 daily | `fast` | 106 | 12 | 2.0 | 27 | 6.5 GiB | 9.43 |
| | `medium_quality` | 511 | 55 | 3.4 | 48 | 11.7 GiB | 8.17 |
| 50 hourly | `fast` | 6.4 | 1.3 | 0.2 | 1.5 | 0.9 GiB | 11.08 |
| | `medium_quality` | 45 | 2.2 | 1.8 | 2.2 | 2.5 GiB | 8.81 |

To repeat this, install LightGBM and the dependency group `benchmarks` in a
checkout and run `python -m benchmarks.speed_memory`.
