# Train a Transformer with your own PyTorch layers

Use `custom_encoder`, `custom_decoder` or both to change how the Transformer
reads history and predicts future steps. Falak constructs the windows, fits
the input projections, estimates the output head and manages checkpoints.

This example uses the built-in history encoder and a single PyTorch decoder
layer. It trains on 18 dates and predicts the two days following the 24th
date using the additional six observations as context.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from falak_ml import forecast


def custom_decoder(width):
    return torch.nn.TransformerDecoderLayer(
        width, 1, dim_feedforward=2 * width, batch_first=True, dropout=0.0
    )


steps = np.arange(24)
history = pd.DataFrame(
    {
        "unique_id": "A",
        "ds": pd.date_range("2026-01-01", periods=len(steps)),
        "y": np.sin(steps / 2) + steps * 0.15,
    }
)
recipe = forecast.neural(
    "transformer",
    context=6,
    block_size=2,
    hidden_size=4,
    epochs=1,
    custom_decoder=custom_decoder,
)
model = recipe.fit(history.head(18))
with TemporaryDirectory() as folder:
    path = Path(folder) / "forecaster.npz"
    model.save(path)
    deployed = forecast.load_neural(path, custom_decoder=custom_decoder)

print(deployed.predict(history, horizon=2))
```

## Block contracts

Pass a named function or class taking one positional argument, the token
width `max(4, hidden_size)`. It must build a fresh `torch.nn.Module`. Use
batch-first tensors and preserve shape, device and dtype.

- An encoder accepts `forward(source)` with shape `(batch, context, width)`.
  It receives projected history tokens. Add positional information in your
  module if it needs the order of observations.
- A decoder accepts `forward(query, memory, *, tgt_mask)`. It returns one
  tensor with the same shape as `query`, namely `(batch, steps, width)`.
  `memory` holds the encoder outputs. The query includes future inputs, lead
  embeddings and the latest memory token. Honor the Boolean mask. A true entry
  forbids a lead from attending to a later lead. An arbitrary module can
  ignore this mask, so test that changing a later input leaves earlier
  predictions unchanged if your workflow relies on this property.
- Set layer counts inside the blocks you replace. When replacing both blocks,
  also configure attention heads and normalization inside them.
  `activation` and `dim_feedforward` still control the output head.

## Saving and resuming

For custom blocks, `FittedNeural.save` writes numeric weights and qualified
factory names. The file does not import modules or store Python code.
Supply the same factories to `load_neural` and keep their source and versions
with the deployment. `Predictor.save` stores the [whole network and its
code](persistence.md#save-any-model) instead. A name match cannot detect an implementation change.
For interrupted runs, use the same recipe with `checkpoint=path, resume="auto"`.

Factories must support construction on the PyTorch meta device during load.
Use float32 parameters and persistent float32 buffers only. Keep all learned
state in the state dictionary. Avoid data-dependent initialization.
Custom decoders cannot provide the built-in attention report. ONNX export
and saving a multi-model Predictor require built-in blocks.
