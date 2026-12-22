# Recurrent forecasts

Choose a direct model to predict a block of leads together. Choose an
autoregressive model to simulate how an early outcome changes later ones
in the same trajectory.

| Recurrent cell | Direct block | Autoregressive |
| --- | --- | --- |
| Elman RNN | `rnn` | `ar_rnn` |
| GRU | `gru` | `ar_gru` |
| LSTM | `lstm` | `deepar` |

The example fits both kinds on the same history. The promotion schedule
was available before the first observation. The future frame contains
only identifiers, dates and the schedule.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

day = np.arange(98)
schedule = pd.DataFrame(
    {
        "unique_id": "store",
        "ds": pd.date_range("2025-01-01", periods=len(day)),
        "promo": (day % 9 == 0).astype(float),
        "known_at": "2024-12-01",
    }
)
demand = 50 + 6 * np.sin(2 * np.pi * day / 7) + 8 * schedule["promo"]
history = schedule.assign(y=demand).iloc[:-7]
future = schedule.tail(7)

options = dict(
    context=21, block_size=7, epochs=3, hidden_size=16,
    num_layers=2, recurrent_dropout=0.15, device="cpu",
)
direct = forecast.neural(
    "gru", hidden_fc_sizes=[16, 8], activation="relu", **options
).fit(history, known=["promo"])
print(direct.predict(history, horizon=7, future=future))

recursive = forecast.neural("deepar", **options).fit(history, known=["promo"])
paths = recursive.predict_samples(
    history, horizon=7, future=future, num_samples=100, seed=23
)
print(paths.head())
```

## Configure the stack

- `num_layers` counts recurrent layers, from 1 through 32. Each uses
  `hidden_size` units. The default is a single layer.
- `recurrent_dropout` masks activations passed from one layer to the next
  during training. Use a rate in `[0, 1)`. A positive rate requires at
  least two layers. Evaluation and sampling disable these masks. To
  generate paths, choose a likelihood or use the separate
  [decoder dropout](neural.md) option on a direct point model.
- Training checkpoints preserve the random stream for both kinds of
  masks. Continue with the same architecture and rates.

## Configure the output

Direct models combine the last encoded state, a learned embedding for
the lead and that lead's known inputs. A shared decoder maps this vector
to a forecast. By default the decoder has one hidden layer of
`hidden_size` units with SiLU activation. Set `hidden_fc_sizes` to a
sequence of up to 32 positive widths and choose `activation` from
`silu`, `relu`, `gelu`, `tanh` and `sigmoid`. Use `hidden_fc_sizes=[]`
for a linear output without hidden activation or decoder dropout.

A linear map of the past target values is added to the decoder's output.
It has a weight for every lead and past value, because the last state of
a small network can't hold a whole season. On public monthly and quarterly
series it cut the error of `gru` by 14 to 21 percent, on hourly series by
a third or more. Daily and weekly series changed little. Saved models keep
the network they were trained with. Set `linear_skip=False` to train the
recurrent part alone, for example to resume a training checkpoint from
Falak ML 0.7.0 or older.

Autoregressive models train with observed lagged targets and each step's
known inputs. They project the recurrent output directly to distribution
parameters. During simulation, each sampled value becomes the next lagged
target. These models reject direct decoder options. See the
[neural guide](neural.md) for likelihoods and prediction beyond one block.
