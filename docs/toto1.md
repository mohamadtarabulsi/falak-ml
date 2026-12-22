# Forecast with Datadog Toto 1

Install with `python -m pip install "falak-ml[toto1]"` from a checkout.
[Datadog's original Toto Base](https://huggingface.co/Datadog/Toto-Open-Base-1.0)
predicts a mixture of Student's t distributions for each of the next 64
steps. For a rolling comparison against repeating the previous week's values,
start with a daily CSV containing `unique_id`, `ds` and `y`.

```python
from falak_ml.forecast import run, seasonal, toto1_model

scores = run(
    "daily.csv",
    {"weekly": seasonal(7), "toto": toto1_model()},
    horizon=7,
    windows=4,
    select=False,
    ensemble=False,
)
print(scores.leaderboard)
```

The model uses target history alone. Leave `known` empty. Each series runs
independently by default. The network reads 16 of them at a time, and each
gets the same forecast as alone. In a [Predictor](predictor.md) the series
can start on different dates. For related series measured on the same grid
with the same first date and release schedule, use `joint=True` to let
attention combine their histories. Adding or removing a series can then
change the other forecasts.

Toto reads at most the latest 4,096 steps of each series, the longest
history it saw in training. On public hourly traffic data, twice as many
steps raised its error by 9%.

## Get a median and an 80% interval

```python
from falak_ml.forecast import prepare, toto1_quantiles

panel = prepare("daily.csv")
history, future = panel.window(panel.next_date, horizon=7)
predict = toto1_quantiles(
    joint=True, quantiles=(0.1, 0.5, 0.9), num_samples=500, seed=17
)
print(predict(history, future, freq=panel.freq))
```

The point model feeds its mean forecasts back into history for longer
horizons. The quantile model instead draws complete paths in batches of 16
and reports empirical percentiles per date. Each series in independent mode
starts from the same seed, so those draws cannot estimate cross-series
dependence. More samples reduce simulation noise. Check coverage on held-out
windows before relying on the intervals.

Reporting delays count toward the 64 steps in a patch. For each further
patch the network reads the predicted one and keeps what it knows about the
earlier ones. The forecast is the same as if it read the whole history
again. Both factories default to CPU and accept `device="cuda"`.

## Checkpoint and verification

The first call downloads only configuration and safetensors from the
[Apache-2.0 checkpoint at the pinned revision](https://huggingface.co/Datadog/Toto-Open-Base-1.0/tree/0411ceb27bdf7fc3e4892e99edc8ad08192dc3c5).
Supply a local directory as a `pathlib.Path` for offline inference or a full
commit hash as `revision` to select another compatible revision. Falak
adapts the Base 1.0 forward pass from
[Datadog's code](../THIRD_PARTY_NOTICES.md#datadog-toto-1). It reads the
checkpoint's fused projection weights directly and never executes downloaded
Python.

We checked the point forecasts against
[Datadog's reference implementation](https://github.com/DataDog/toto)
in [toto-ts 0.2.0](https://pypi.org/project/toto-ts/0.2.0/), using CPU
float32 and standard attention. The inputs were two series of 253 observations
from `numpy.random.default_rng(17).normal(4, 1, (2, 253))`. The reference
used three masked leading zeros and `TotoForecaster.generate_mean` for 66
steps. The largest absolute differences were 7.16e-7 independently and
1.44e-6 jointly. The offline regression tests check both modes with a small,
seeded two-layer checkpoint. They also check repeatability and ordering of
the sampled percentiles. Falak uses NumPy for sampling, so individual draws
differ from the provider's PyTorch sampler.
