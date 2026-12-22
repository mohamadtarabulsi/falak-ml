# Run TiRex on an aligned panel

[TiRex 2](https://huggingface.co/NX-AI/TiRex-2) accepts multiple targets
and covariates. Install the CPU or CUDA build of PyTorch for your machine
and run `pip install "falak-ml[tirex2]"`. The first call downloads
the [pinned configuration and safetensors](https://huggingface.co/NX-AI/TiRex-2/tree/352636173653592b6dceb3fbeee9224ca97952a9)
and reuses the network across windows.

## Compare stores with a scheduled promotion

Use a daily CSV with `unique_id`, `ds`, `y`, numeric `promotion` and
`known_at`, the time at which the promotion was scheduled. Include future
promotion dates with blank targets. Only pass promotions already scheduled at
the forecast origin.

```python
from falak_ml.forecast import run, seasonal, tirex2_model

report = run(
    "sales.csv",
    {"last_week": seasonal(7), "tirex2": tirex2_model(joint=True)},
    known=("promotion",),
    horizon=7,
    windows=4,
    select=False,
    ensemble=False,
)
print(report.leaderboard)
```

By default, each store has its own query. With `joint=True`, the network
sees all stores and their known inputs together. This can help when
different stores share demand patterns. It also increases memory use.
The default device is CPU. Pass `device="cuda"` for CUDA or reduce
`batch_size` to process fewer queries together.

## Inspect model quantiles

```python
from falak_ml.forecast import prepare, tirex2_quantiles

panel = prepare("sales.csv", known=("promotion",))
history, future = panel.window(panel.next_date, horizon=7)
predict = tirex2_quantiles(quantiles=(0.1, 0.5, 0.9), joint=True)
rows = predict(history, future, freq=panel.freq)
print(rows[rows.ds >= panel.next_date])
```

The provider's quantiles are direct model outputs. The point forecaster
uses the median. With delayed observations, the prediction window also
covers the gap before the origin. Retain those dates when passing known
inputs. Both providers accept only levels available in the checkpoint.

TiRex 2 forecasts at most 320 steps, including any reporting delay. It reads
the latest 2,048 observations of each series. The original TiRex reads as
many and has no such limit on the steps.

## Add inputs without future values

Name columns such as store visits in `past`. TiRex 2 reads their history
beside the target. Series can start on different dates.

```python
from falak_ml.forecast import Predictor, hub_model, seasonal

predictor = Predictor(7, past=("visits",)).fit(
    "sales.csv",
    {
        "last_week": seasonal(7),
        "tirex2": hub_model("tirex2", "NX-AI/TiRex-2"),
    },
    windows=4,
)
print(predictor.leaderboard())
```

`hub_model` lets the predictor [save the model by its ID](checkpoints.md).

## Use the original TiRex

This version forecasts each series separately and accepts no covariates.
First check that you may use it. The
[NXAI Community License](https://huggingface.co/NX-AI/TiRex/blob/43ebaaff068c1390785c387b3e5178df3f4c92ca/LICENSE)
covers both the weights and the `tirex-ts` package that the extra installs:

- An organization with more than 100 million euros of annual revenue,
  counting its parent, subsidiaries and affiliates, needs a commercial license
  from NXAI before it uses TiRex in a commercial product or service.
- If you offer a product or service that uses TiRex, or pass on the weights or
  the package, show "Built with technology from NXAI" in a prominent place: a
  related website, the app, a blog post, the about page or the documentation.
- If you pass on the weights or the package, also include the license and the
  notice that it asks for. This covers weights that you trained from TiRex.

TiRex 2 has no such limits. It uses the Apache License 2.0.

If your use qualifies, run `python -m pip install "falak-ml[tirex]"` and set
`acknowledge_license=True`.

```python
from falak_ml.forecast import run, tirex_model

model = tirex_model(acknowledge_license=True)
report = run("daily.csv", {"tirex": model}, horizon=7, windows=4)
print(report.future)
```

For direct quantiles, call `tirex_quantiles(acknowledge_license=True)`.
The loader checks the SHA-256 digest of
[model.ckpt](https://huggingface.co/NX-AI/TiRex/tree/43ebaaff068c1390785c387b3e5178df3f4c92ca)
before calling PyTorch's weights-only loader. To use a different trained
checkpoint, supply a trusted directory as a `pathlib.Path` and its
independently verified `sha256`. TiRex 2 accepts a directory containing
`config.json` and `model.safetensors`. Neither provider needs remote
Python code. See the authors' [TiRex](https://nx-ai.github.io/tirex/)
and [TiRex 2](https://nx-ai.github.io/tirex-2/) guides for model details.
