# Forecast with Chronos

Compare a pretrained model against a seasonal baseline without training a
network. Falak calls Amazon's [Chronos package](https://github.com/amazon-science/chronos-forecasting)
directly. From a source checkout, install the optional dependencies with
`python -m pip install "falak-ml[chronos]"`. The first forecast downloads the
selected checkpoint from Hugging Face. Later calls with the same forecaster
reuse its loaded weights.

## Compare median forecasts

This example scores four weekly forecasts, then predicts the next week.
Replace `sales` with a DataFrame or a CSV path for your own data.

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import prepare, run, seasonal
from falak_ml.forecast.chronos import chronos_model, chronos_quantiles

days = np.arange(112)
sales = pd.DataFrame({
    "unique_id": "store-1",
    "ds": pd.date_range("2025-01-01", periods=len(days)),
    "y": 50 + days / 5 + 8 * np.cos(2 * np.pi * days / 7),
})
results = run(
    sales,
    {"weekly": seasonal(7), "chronos": chronos_model()},
    horizon=7,
    windows=4,
    ensemble=False,
    select=False,
)
print(results.leaderboard)
print(results.future)
```

`chronos_model()` returns the median, including for sample-based T5.
The runner computes any calibrated intervals using historical errors.
To see the model's own distribution, request quantiles directly.

## Get model quantiles

```python
panel = prepare(sales)
origin = panel.next_date
history, future = panel.window(origin, horizon=7)
forecast = chronos_quantiles(quantiles=(0.1, 0.5, 0.9))
rows = forecast(history, future, freq=panel.freq)
print(rows[rows.ds >= origin].pivot(
    index=["unique_id", "ds"], columns="quantile", values="prediction"
))
```

Each future row produces one prediction per requested probability, in
the requested order. With delayed publication, `window()` includes rows
between the last released observation and the forecast origin. Keep them
during inference, then filter by origin as shown. History is truncated to
the checkpoint's context length.

## Use it in a Predictor

`hub_model` names the checkpoint by its ID. A [Predictor](predictor.md) can then
compare it with models trained on your data, and an archive reloads it on
another computer without storing the weights.

```python
from falak_ml import forecast

predictor = forecast.Predictor(7).fit(
    sales,
    {
        "weekly": forecast.seasonal(7),
        "chronos": forecast.hub_model("chronos", "amazon/chronos-3-tiny"),
    },
    windows=2,
)
print(predictor.leaderboard())
predictor.save("sales.zip", data_only=True)
```

A plain `chronos_model()` works in `fit` too, but such a predictor can't be
saved. [Use pretrained models in a predictor](checkpoints.md) covers saving,
loading and weights in your own folder. [Fine-tune Chronos](adapt.md) trains any
of these checkpoints on your data and keeps the result in a predictor.

## Share information across series

Chronos-2 and Chronos-3 forecast each series on its own by default. Set
`cross_learning=True` to let the series of a batch read each other, or `"both"`
to average that forecast with the separate one. A batch holds `batch_size` rows
(32 by default), one for each series and one for each of its known and past
features.

It is off because it helped little on average and hurt with a known promotion.
The table shows the change of the error (MASE) with full batches, and its
standard error. Minus is better. Each M4 row covers 96 to 240 series in at
least three separate samples. The stores are 48 made-up series, twelve to
a batch.

| Data | Chronos-2 Small | Chronos-2 | Chronos-3 Tiny |
| --- | --- | --- | --- |
| M4 hourly | -0.6% (1.1) | -2.7% (2.5) | -0.6% (1.7) |
| M4 daily | +3.1% (2.0) | +1.4% (1.7) | +2.4% (1.4) |
| M4 weekly | -1.3% (1.4) | -3.7% (2.8) | -0.4% (1.7) |
| Stores | -2.3% (1.6) | -1.0% (1.7) | -0.3% (1.1) |
| Stores with a known promotion | +21.5% (4.2) | +44.5% (5.9) | +11.3% (3.0) |

Single samples of 48 series ranged from 8% better to 10% worse. With four
series per batch the promotion still cost 7% to 9%. So compare both settings on
your own series with `run` before you turn it on. Keep in mind:

- A forecast then depends on which series share its batch. Falak sorts the
  series by `unique_id` and fills one batch after another. So adding, dropping
  or renaming a series changes the others, and the order of your rows does not.
  A backtest on 200 stores does not describe a later forecast of five. Score
  the series and the `batch_size` that you will use.
- A backtest stays fair. All series of a call end at the same date, so no
  series sees the later values of another.
- A single series has nothing to share, and the setting changes nothing.

## Forecast far ahead

Chronos-3 and Chronos-2 predict up to 1,024 steps at once, Bolt and T5 up to
64. A longer forecast, counting any reporting delay, runs in rounds. Each
round reads the one before as if it had happened, and known features still
apply to every step. Falak warns once and names the limit, because errors
grow with each round. On the last 128 hours of 80 M4 series, Chronos-Bolt Tiny
had an error (MASE) of 0.96 in its first round and 1.37 in its second.
Chronos-2 Small, which predicts all 128 at once, had 0.92 and 1.19. Repeating
the last week gave 2.80 and 2.79.

A long forecast also needs more memory, since every later round of Chronos-3,
Chronos-2 and Bolt follows nine paths per series. Lower `batch_size` if it runs
out. Chronos-T5 follows only its median from round to round, so its ranges
after step 64 are too narrow.

## Pick a checkpoint

Pass a model ID as the first argument to either factory. The default
[`autogluon/chronos-2-small`](https://huggingface.co/autogluon/chronos-2-small)
is a 28M-parameter checkpoint. CPU inference is the default. To run on
a CUDA device, install a compatible PyTorch build and set `device="cuda"`.
With several GPUs, `hub_model(..., devices="all")`
[splits the series over them](speed-and-memory.md#use-one-gpu-or-several).

| Family | Supported IDs | Known features | Steps at once | Quantiles |
| --- | --- | --- | --- | --- |
| [Chronos-3](https://huggingface.co/amazon/chronos-3) | `amazon/chronos-3-` followed by `tiny`, `mini`, `small`, `base` or `large`. `amazon/chronos-3` is the base size | Optional | 1,024 | 0.001 to 0.999 |
| [Chronos-2](https://huggingface.co/amazon/chronos-2) | `amazon/chronos-2`, `autogluon/chronos-2-small`, `autogluon/chronos-2-synth` | Optional | 1,024 | 0.01 to 0.99 |
| [Chronos-Bolt](https://huggingface.co/amazon/chronos-bolt-tiny) | `amazon/chronos-bolt-` followed by `tiny`, `mini`, `small` or `base` | No | 64 | 0.1 to 0.9 |
| [Chronos-T5](https://huggingface.co/amazon/chronos-t5-tiny) | `amazon/chronos-t5-` followed by `tiny`, `mini`, `small`, `base` or `large` | No | 64 | Any, from samples |

AutoGluon keeps copies of the `amazon/` Chronos-2, Bolt and T5 files under its
own name, such as `autogluon/chronos-2` and `autogluon/chronos-bolt-small`.
The weights are the same. Use the `amazon/` name here.

- For Chronos-2 and Chronos-3, pass `covariates=True` to include numeric
  features. Use `known=("price",)` in `run` or `prepare` and provide prices
  through the forecast horizon with `known_at` earlier than every origin
  where they are used. Chronos also reads the features named in `past`, up
  to the origin and without future values. By default each target is
  forecast independently. See
  [sharing information across series](#share-information-across-series).
- Chronos-3 needs `chronos-forecasting` 3.0.0 or newer. With an older version
  the first forecast stops, names both versions and says what to install. The
  other families also run with version 2.
- For daily or coarser data, Chronos-3 averages in a forecast of the first
  differences of each trending series, as its own data frame method does.
- Pass `fast=True` to use 16-bit weights and read each series once instead of
  also reading it upside down. On processors that run 16-bit weights natively,
  Chronos-3 takes about a fifth of the time. In 17 public tasks each step changed
  the average error by at most 0.1%. Other processors keep 32 bits.
- Chronos-T5 estimates quantiles from `num_samples=100` trajectories with
  `seed=0`. Keep the seed, batch size, hardware and package versions fixed
  when comparing runs. It follows at most 320 trajectories at once, so three
  series at a time by default, but always at least one whole series. That takes
  about 1.7 GB with the tiny model and more with larger ones. Lower
  `num_samples` if memory still runs out. Other families estimate quantiles
  directly and reject levels outside the range in the table.
- Check the model card for training sources before benchmarking on a public
  dataset. The release rules govern inputs at each origin. They cannot
  exclude overlap with a checkpoint's original training data.

## Reproduce a run offline

The [checkpoint list](../src/falak_ml/forecast/_chronos_source.py)
pins an immutable revision for each model. Pass a full 40-character commit
hash as `revision` to select a different snapshot of the same model. Falak
requests only configuration files and safetensors weights, without a Hub
token or remote model code. The listed checkpoint cards declare Apache 2.0.
Weights are downloaded separately from Falak.

After the initial download set `HF_HUB_OFFLINE=1` to reuse the Hugging Face
cache. Alternatively, pass a trusted local directory as a `pathlib.Path`,
for example `chronos_model(Path("models/chronos-2-small"))`. It must contain
`config.json` and a single `model.safetensors` file for a supported
architecture. Include the matching `generation_config.json` when provided.
