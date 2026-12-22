# Tune attention depth and history windows

Use `transformer` to ask a separate question of the history for each
forecast lead. Use `patchtst` to attend to groups of recent observations.
For hourly demand, a one-day patch over a seven-day history reduces 168
observations to 13 tokens when the stride is 12 hours.

Install the [neural extra](neural.md). The example trains both networks
on the same hourly data, then checks that reloading a fitted network
reproduces its sampled paths with a fixed seed.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from falak_ml import forecast

hours = np.arange(336)
history = pd.DataFrame({
    "unique_id": "plant",
    "ds": pd.date_range("2026-01-01", freq="h", periods=len(hours)),
    "y": 40 + 5 * np.sin(hours * np.pi / 12) + hours / 30,
})
shared = dict(
    context=168, block_size=6, epochs=2, hidden_size=16,
    num_attention_heads=2, num_encoder_layers=2, dim_feedforward=32,
    dropout=0.1, calendar=False,
)
recipes = [
    forecast.neural("transformer", num_decoder_layers=2, **shared),
    forecast.neural("patchtst", patch_length=24, patch_stride=12, **shared),
]

with TemporaryDirectory() as folder:
    for recipe in recipes:
        initial = history.iloc[:-12]
        trained = recipe.fit(initial, freq="h")
        path = Path(folder) / f"{recipe.architecture}.npz"
        trained.save(path)
        loaded = forecast.load_neural(path)
        options = dict(horizon=6, num_samples=10, seed=27)
        pd.testing.assert_frame_equal(
            trained.predict_samples(initial, **options),
            loaded.predict_samples(initial, **options),
            check_exact=True,
        )
        updated = loaded.fine_tune(history, new_only=True)
        print(updated.predict(history, horizon=6))
        print(updated.report(history, horizon=6).attention.head())
```

## Choose a design

| Setting | Effect | Default |
| --- | --- | --- |
| `num_attention_heads` | Splits the model width into equally sized heads. Must divide `max(4, hidden_size)`. | First valid choice from 4, 2, 1 |
| `num_encoder_layers` | Stacks 1–32 self-attention layers over the history or patches. | 1 |
| `num_decoder_layers` | Stacks 1–32 masked lead decoders for `transformer` only. | 1 |
| `dim_feedforward` | Sets the intermediate width of each feedforward block. | Twice the model width, except the final Transformer prediction head which uses the model width |
| `patch_length` | History steps per PatchTST token, up to `context`. | One third of the context rounded down, bounded to 1–16 |
| `patch_stride` | Distance between PatchTST token starts, 1 through `patch_length`. | Half a patch rounded down, at least 1 |

Each Transformer decoder masks later lead queries. A known event at lead
six can change the sixth prediction without changing the first five.
PatchTST uses one encoder across all channels and adds a separate adjustment
for covariates. Its last patch repeats the final observed step as needed
to include the end of the history.

The attention report averages heads at the last cross-attention layer for
Transformer and the last encoder layer for PatchTST. Patch dates are
inclusive and exclude padding. These weights describe attention within
the model. To measure forecast sensitivity, use
[feature perturbations](explain.md).

Save the trained weights to reuse an architecture or fine-tune on a
different ID with the same feature schema. Changing the architecture
requires a fresh fit. Evaluate each choice on the same rolling windows
before using it for future forecasts.

## Choose the activation and normalization

For Transformer and PatchTST, `activation` controls the pointwise layers in
the encoder. Transformer also uses it in its decoder and prediction head.
For TFT, `feed_forward` changes the residual update after attention and
leaves variable selection and recurrent processing intact.

| Option | Default | Alternatives |
| --- | --- | --- |
| `activation` on Transformer and PatchTST | `GELU` | `ReLU`, `GLU`, `Bilinear`, `ReGLU`, `GEGLU`, `SwiGLU` |
| `feed_forward` on TFT | `GatedResidualNetwork` | All seven Transformer activations |
| `norm_type` on all three | `LayerNorm` | `LayerNormNoBias`, `RMSNorm` |

Names are case insensitive. The five gated options project each input to
a value and a control vector. They multiply the value by the control
after applying sigmoid, identity, ReLU, GELU or SiLU respectively.
`dim_feedforward` specifies the width **after** gating. Gated blocks
therefore learn a larger input projection at the same setting.

Each normalizer operates independently on one token at a time.
`LayerNormNoBias` removes both the learned scale and offset.
`RMSNorm` rescales by the root mean square with a learned gain and
preserves the mean component of the input.

### Measure the cost on held-out hours

This example trains on the first 288 hours of a synthetic series.
Every six hours it supplies the observations available up to that point
to the frozen model. The 48 held-out hours each contribute once to the
mean absolute error (MAE).

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

hours = np.arange(336)
data = pd.DataFrame({
    "unique_id": "plant",
    "ds": pd.date_range("2026-01-01", freq="h", periods=len(hours)),
    "y": 40 + 5 * np.sin(hours * np.pi / 12) + hours / 30,
})
initial = data.iloc[:-48]
for activation, norm in [("GELU", "LayerNorm"), ("SwiGLU", "RMSNorm")]:
    recipe = forecast.neural(
        "transformer", activation=activation, norm_type=norm,
        context=48, block_size=6, hidden_size=16, num_decoder_layers=2,
        epochs=5, seed=27, calendar=False,
    )
    fitted = recipe.fit(initial, freq="h")
    future = fitted.future_frame(initial, horizon=6)
    _, network = fitted.prepare_network(initial, future, freq="h")
    size = sum(parameter.numel() for parameter in network.parameters())
    errors = []
    for stop in range(len(initial), len(data), 6):
        predicted = fitted.predict(data.iloc[:stop], horizon=6)
        actual = data.y.iloc[stop : stop + 6].to_numpy()
        errors.extend(np.abs(actual - predicted.prediction.to_numpy()))
    print(activation, norm, size, round(np.mean(errors), 3))
```

| CPU run, seed 27 | Parameters | MAE |
| --- | ---: | ---: |
| GELU and LayerNorm | 8,993 | 0.784 |
| SwiGLU and RMSNorm | 10,257 | 0.917 |

On this series the larger network cost 1,264 extra parameters and had
higher error. Both the gate and the normalizer changed in this comparison.
To isolate the effect of one option, hold the other fixed and compare on
validation windows from your own series.
