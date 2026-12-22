# Forecast a full promotion schedule with conditional TSMixer

A Saturday sale can change demand on Friday. Set `conditional=True` to let a
model use the entire known promotion schedule within a forecast block. The
model projects history to the forecast horizon, encodes the future inputs and
mixes the leads together. A separate projection of store attributes conditions
each layer. The default `conditional=False` retains the original TSMixer with
a separate future correction and loads older checkpoints unchanged.

## Compare two schedules

This CPU example fits one model across two stores with different history
lengths. Both schedules are hypothetical plans available by the forecast
cutoff. The only change is the promotion on January 27.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = np.arange(24)
north = pd.DataFrame(
    {
        "unique_id": "A",
        "ds": pd.date_range("2025-01-01", periods=24),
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
    "tsmixer",
    conditional=True,
    context=7,
    block_size=3,
    hidden_size=8,
    ff_size=7,
    num_blocks=2,
    epochs=2,
    static_embeddings={"store": 3},
)
model = recipe.fit(data, known=["sale"], past=["stock"], categorical=["store"])
plan = model.future_frame(data, horizon=3).assign(sale=0, known_at="2024-12-01")
first = model.predict(data, horizon=3, future=plan)
plan.loc[plan.ds == "2025-01-27", "sale"] = 2
changed = model.predict(data, horizon=3, future=plan)
print(first.assign(with_promotion=changed.prediction))
```

Compare January 25 in the two columns. A change on January 27 can alter the
earlier prediction. The difference measures model sensitivity to the plan.
Estimating the causal effect of a promotion requires a separate study.

## Choose inputs and block length

- Put observed inventory in `past`. The future grid needs no realized stock.
  Supply a release timestamp for the actual promotion plan in `known_at`.
  Every scheduled value supplied for a block must be available at the cutoff.
- Set `block_size` to the length of the schedule typically available. For a
  shorter horizon, pass a plan through the end of the block all the same.
  `predict` returns the requested leads, and they equal the first leads of a
  forecast for the whole block. If the plan stops with the horizon, the
  network pads the missing feature positions with zeros, which it did not see
  in training. Without `known` columns the dates are enough, so every
  forecast uses the whole block.
- Use `num_blocks` for mixer depth, `hidden_size` for its internal channel
  count and `ff_size` for the feedforward layers. `normalize_before=False`
  moves layer normalization after each residual addition. A scalar input
  skips normalization to preserve its signal.

## Implementation check

The conditional layers adapt
[Darts 0.48.1 TSMixer](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/models/forecasting/tsmixer_model.py)
(Apache License 2.0) and its source, pytorch-tsmixer (MIT). Falak separates
field types, supports partial blocks and uses its own seeded dropout and
prediction heads.
[The regression test](../tests/test_forecast_neural_tsmixer.py) checks a
fixed-weight seven-step input and three-step output against the upstream
module's predictions and input derivatives with both normalization orders.
The test covers the computation within a block. Training and inference also
have separate tests for releases, sampling and checkpoint round trips.
