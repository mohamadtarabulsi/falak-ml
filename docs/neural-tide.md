# Give TiDE separate paths for observations and plans

A shop knows next week's promotion schedule but only has inventory
counts up to today. TiDE can learn one representation of past inventory
and another of promotions across the entire window. Changing a future
promotion can affect every forecast in that block.

Install the [neural dependencies](neural.md). The example pools two shops
with different history lengths, learns a static embedding for each shop
and samples six demand paths covering four days.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = np.arange(24)
north = pd.DataFrame(
    {
        "unique_id": "A",
        "ds": pd.date_range("2025-01-01", periods=len(days)),
        "y": 5 + days % 8,
        "sale": days % 3,
        "stock": days + 2,
        "store": "north",
        "known_at": "2024-12-01",
    }
)
south = north.iloc[2:].assign(unique_id="B", store="south")
data = pd.concat([north, south.assign(y=south.y + 3)], ignore_index=True)
recipe = forecast.neural(
    "tide",
    context=7,
    block_size=3,
    hidden_size=8,
    epochs=2,
    static_embeddings={"store": 3},
    likelihood="quantile",
    tide={
        "temporal_width_past": 3,
        "temporal_width_future": 4,
        "temporal_hidden_size_past": 9,
        "temporal_hidden_size_future": 7,
        "use_layer_norm": True,
    },
)
model = recipe.fit(data, known=["sale"], past=["stock"], categorical=["store"])
future = model.future_frame(data, horizon=4).assign(sale=0, known_at="2024-12-01")
paths = model.predict_samples(
    data, horizon=4, future=future, num_samples=6, seed=44
)
print(paths.head())
```

The shop published the planned discounts on December 1. Use the actual
publication timestamps in your data. Falak checks those timestamps before
accepting the plans. The second block uses the predicted demand from the
first three days. It needs only the fourth day's known features. Missing
positions at the end of the block are padded after projection. A plan that
already lists the fifth and sixth day is accepted and changes nothing.

## Choose the projections

Omit `tide` to keep the original [dense architecture](neural-dense.md)
and existing weight shapes. Pass `tide={}` to enable both projections with
the defaults below. A saved network records the choice and all fitted
weights. Changing the architecture requires another fit.

| Key inside `tide` | Default | Effect |
| --- | --- | --- |
| `temporal_width_past` | 4 | Number of learned channels per historical row of observed features. |
| `temporal_width_future` | 4 | Number of learned channels per row of known features over history and forecast. Calendar features and the quantile level also use this path when enabled. |
| `temporal_hidden_size_past` | `hidden_size` | Width of the hidden layer in the observed projection. |
| `temporal_hidden_size_future` | `hidden_size` | Width of the hidden layer in the known projection. |
| `use_layer_norm` | `False` | Normalize residual block outputs with at least two channels. Normalizing a single value would erase the signal. |

Set a projection width to zero to pass that group through directly. Omit
its hidden size in that case. Absent groups allocate no projection
parameters. Static features enter the encoder once per window. Choose
projection sizes with rolling validation on the intended forecast horizon.

## Numerical check

The residual blocks and covariate layout adapt the
[Darts 0.48.1 TiDE module](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/models/forecasting/tide_model.py).
With the same fixed coefficients, a seven-step history, three leads, and
dropout and normalization disabled, the two CPU implementations gave
identical float32 forecasts and input gradients with both projected and
raw covariates. The [regression test](../tests/test_forecast_neural_tide.py)
checks the projected outputs and sensitivity to future inputs against that
reference. It runs without installing Darts. This comparison covers a
single forward and backward pass, excluding training and data preparation.
