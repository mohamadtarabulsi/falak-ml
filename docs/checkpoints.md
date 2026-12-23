# Use pretrained models in a predictor

Pretrained models forecast without any training. A [Predictor](predictor.md)
can compare them with other candidates and save the result. The archive
never contains the provider's weights.

- `hub_model` names a published model by its ID. The archive stores the ID
  and commit, so it reloads anywhere the weights can be downloaded.
- `checkpoint_model` binds weights in a folder of yours. The archive stores
  their SHA-256 digests and needs an identical copy to reload.

## Use a published model

Install the provider with `python -m pip install "falak-ml[chronos]"`. The first
forecast downloads the weights from Hugging Face.

```python
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from falak_ml import forecast

days = np.arange(128)
sales = pd.concat([
    pd.DataFrame({
        "unique_id": store,
        "ds": pd.date_range("2025-01-01", periods=len(days))[start:],
        "y": (80 + days / 3 + 15 * np.cos(2 * np.pi * days / 7))[start:],
    })
    for store, start in (("east", 0), ("west", 60))
])
predictor = forecast.Predictor(7).fit(
    sales,
    {
        "weekly": forecast.seasonal(7),
        "chronos": forecast.hub_model("chronos", "amazon/chronos-3-tiny"),
    },
    windows=2,
)
print(predictor.leaderboard())

with TemporaryDirectory() as directory:
    predictor.save(f"{directory}/sales.zip", data_only=True)
    restored = forecast.Predictor.load(f"{directory}/sales.zip")
    print(restored.predict(model="chronos"))
```

Each forecast date takes one call for all series, including series that
start on different dates. The supported families are `chronos`,
`patchtstfm`, `t0`, `tirex2`, `toto` and `toto1`. Each accepts the options of
its factory in the [table below](#supported-families). Set `quantiles` to use
the model in `auto_quantiles` or `Predictor.fit_quantiles`.

Recipes for the same model ID, commit and device share one copy of the
weights in memory, such as a median and a quantile recipe.

## Inputs that a pretrained model reads

Declare inputs with `known`, `past`, `static` and `categorical`, as for any
other model. The network reads what the table lists. Falak warns about any
other `past`, `static` or `categorical` input by name. A model that can't
read `known` inputs stops with an error. Chronos and Toto are the exception:
without `covariates=True` they ignore every input and say nothing.

| Name | Known in advance | Past only | Series in one call |
| --- | --- | --- | --- |
| `t0`, `tirex2` | Yes | Yes | Any first dates |
| `timesfm3` | Yes | Yes | Equal lengths. With `joint=True` any first dates |
| `chronos`, version 2 and 3 | With `covariates=True` | With `covariates=True` | Any first dates |
| `tirex`, `toto1` | No | No | Any first dates |
| `toto` | With `covariates=True` | No | Any first dates |
| `patchtstfm` | No | No | Equal lengths |

Where a call needs equal lengths, Falak makes one call per length. No model
in this table reads `static` or `categorical` inputs. An extra input can also
make a forecast worse, so compare the model with and without it.

Published networks compute with 32-bit numbers. Falak passes most tables on
in their own unit. It first rescales a series with values above 1e15, with
changes that are tiny next to its level, or with a very small spread, and
returns the forecast in your unit.

## Save a predictor that uses local model weights

Keep the checkpoint directory alongside your deployment, because the archive
excludes its path.

Run `python -m pip install "falak-ml[toto]"` on Python 3.12 or later. Set
`TOTO_DIR` to your local [Toto 2.0](toto.md) checkpoint directory, containing
`config.json` and `model.safetensors`. The example forecasts a week for two
related series, saves the full comparison and checks the joint model.

```python
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from falak_ml import forecast

folder = Path(os.environ["TOTO_DIR"])
days = np.arange(128)
history = pd.DataFrame({
    "unique_id": np.repeat(["east", "west"], len(days)),
    "ds": np.tile(pd.date_range("2025-01-01", periods=len(days)), 2),
    "y": np.concatenate([
        80 + days / 3 + 15 * np.cos(2 * np.pi * (days + lag) / 7)
        for lag in (0, 1)
    ]),
})
joint = forecast.checkpoint_model("toto", folder, joint=True)
predictor = forecast.Predictor(7).fit(
    history,
    {"weekly": forecast.seasonal(7), "joint": joint},
    windows=2,
)
expected = predictor.predict(model="joint")

with TemporaryDirectory() as directory:
    path = Path(directory) / "comparison.zip"
    predictor.save(path)
    local = forecast.checkpoint_model("toto", folder, joint=True)
    restored = forecast.Predictor.load(path, checkpoints=[local])
    actual = restored.predict(model="joint")
    pd.testing.assert_frame_equal(expected, actual)
    print(restored.predict())
```

Use the same `checkpoints=[...]` argument with
[StaggeredPredictor](staggered-predictor.md). Supply one matching recipe
for each distinct checkpoint configuration in the archive. To move
between machines, change the folder argument on the receiving machine.
Match the inference options, including the device, and install the same
provider version to reproduce the results.

## Supported families

Each name accepts the options of the linked point forecast factory, except
`checkpoint` and `revision`. Supply a local `Path` as the second argument.

| Name | Factory and installation guide |
| --- | --- |
| `chronos` | [chronos_model](chronos.md) |
| `patchtstfm` | [patchtstfm_model](patchtstfm.md) |
| `t0` | [t0_model](t0.md) |
| `timesfm` | [timesfm_model](timesfm.md) |
| `timesfm3` | [timesfm3_model](timesfm3.md) |
| `tirex`, `tirex2` | [tirex_model and tirex2_model](tirex.md) |
| `toto` | [toto_model](toto.md) |
| `toto1` | [toto1_model](toto1.md) |

Most families use the two files above. Chronos also checks
`generation_config.json` when present and needs a complete model.
TiRex 1 uses `model.ckpt` and needs a trusted digest. TiRex 1 and TimesFM 3
also need `acknowledge_license=True`, because their licenses limit who may use
them. Review each provider's terms before using its weights. Only bind files
you trust. File digests detect changes but do not establish who created a
checkpoint. Keep the files unchanged while the predictor is in use.
