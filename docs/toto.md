# Forecast a panel with Toto 2.0

Use [Datadog's Toto 2.0](https://github.com/DataDog/toto/tree/main/toto2)
to forecast each series separately or model related series together. Falak
uses the official `toto-2` package for the network and handles dated inputs,
release cutoffs, batching, fine-tuning and scoring. Install the optional
dependency on Python 3.12 or newer from a source checkout.

```bash
python -m pip install -e ".[toto]"
```

## Compare independent and joint forecasts

The default 4M model downloads about 17 MB on first use. The example compares
both modes with repeating the previous week. Replace `sales` with your own
CSV path or DataFrame containing `unique_id`, `ds` and `y`. Use a dense,
regular grid. `toto_quantiles` with [`probabilistic`](probability.md) also
accepts series that start on different dates. An independent forecast is the
same as when each series is run alone.

A series can be as short as you like, but Toto reads its history in patches
of 32 steps. With fewer values, compare it with repeating the last one. In
tests on about 300 series each, Toto was better on hourly data from 12
values on. On weekly data it was no better up to 31 values, and on daily
data it was worse.

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import (
    prepare, run, seasonal, toto_model, toto_quantiles,
)

days = np.arange(112)
sales = pd.DataFrame({
    "unique_id": np.repeat(["east", "west"], len(days)),
    "ds": np.tile(pd.date_range("2025-01-01", periods=len(days)), 2),
    "y": np.concatenate([
        80 + days / 3 + 15 * np.cos(2 * np.pi * (days + lag) / 7)
        for lag in (0, 1)
    ]),
})
result = run(
    sales,
    {"weekly": seasonal(7), "independent": toto_model(),
     "joint": toto_model(joint=True)},
    horizon=7,
    windows=4,
    ensemble=False,
    select=False,
)
print(result.leaderboard)
print(result.future)
```

Toto reads at most the latest 4,096 steps of each series, the longest
history it saw in training. On public hourly electricity and traffic data,
twice as many steps raised its error by 11% and 23%.

By default Toto processes up to 16 independent series per batch. With
`joint=True` every ID becomes a channel of the same multivariate input.
Each series can influence the others. Use joint forecasts only for related
series that may share data. The entire panel must fit in memory in that mode,
regardless of `batch_size`.

## Get the model's own deciles

`toto_model()` returns the median. The runner calibrates prediction intervals
from past errors. For the model's own quantiles use `toto_quantiles()` on a
prepared window. Pick distinct deciles from 0.1 through 0.9.

```python
plan = prepare(sales)
origin = plan.next_date
history, future = plan.window(origin, horizon=7)
forecast = toto_quantiles(joint=True, quantiles=(0.1, 0.5, 0.9))
rows = forecast(history, future, freq=plan.freq)
print(rows[rows.ds >= origin].pivot(
    index=["unique_id", "ds"], columns="quantile", values="prediction"
))
```

Supply `available_at` when targets arrive late. The prepared window keeps
only targets released strictly before the origin. Predictions include any
steps needed to bridge the delay. The example filters those steps from the
displayed table.

For known features, provide `known_at`, include the feature names in
`known` when calling `prepare` or `run`, and set `covariates=True` on the
model. Supply values for all requested dates. Toto treats these features
as additional channels. Its next-patch architecture uses earlier patches
to predict later ones, so a future promotion may have no effect on the
first 32 steps. Backtest that choice on your own data.

## Fine-tune on earlier dates

Reserve the last two weeks of `sales` for evaluation. Fit on data released
before the first held-out date, then forecast the next seven days.

```python
from falak_ml.forecast import finetune_toto, finetuned_model

plan = prepare(sales)
origin = plan.dates[-14]
fit = finetune_toto(
    sales, "fits/toto", horizon=7, origin=origin,
    steps=2, batch_size=2, joint=True,
)
predict = finetuned_model(fit)
print(predict(*plan.window(origin, 7), freq=plan.freq))
```

By default only the output head learns. For each sampled window, Falak
masks the future targets and scores all nine deciles against the labels
in Toto's normalized space. Use `scope="full"` to train the whole network.
Each window needs at least 32 context steps. The training horizon, including
any release gap, must fit in a single 768-step decoding block.

For scheduled features, pass identical `known` names to `prepare` and
`finetune_toto`. Each training window uses only features whose `known_at`
precedes that window's forecast origin. The saved fit records the feature
order and joint mode. See [fine-tuning](refine.md) for quantile forecasts
and how to continue training.

## Checkpoint and runtime details

- Falak pins the [4M checkpoint](https://huggingface.co/Datadog/Toto-2.0-4m/tree/8306a9801cf98c0f5ffe4b2dcc8f496e616d84d9).
  Larger options are `Datadog/Toto-2.0-22m`, `Datadog/Toto-2.0-313m`,
  `Datadog/Toto-2.0-1B` and `Datadog/Toto-2.0-2.5B`. Pass one as the
  first argument. Use a full commit hash for a revision override.
- The provider code and checkpoints are distributed by Datadog under
  Apache-2.0. Falak downloads only `config.json` and `model.safetensors`.
  To use a trusted offline copy, pass its directory as a `pathlib.Path`.
  Each forecaster reuses its loaded model between calls.
- Inference uses float32 on CPU by default. Choose `device="cuda"` for
  compatible hardware. Falak fills the first patch of 32 values with the first
  value of the series. Toto ignores this padding, unless the series has fewer
  than 32 values. Then it reads the repeated value as data. Long forecasts use
  768-step decoding blocks.
