# Configure TiDE and TSMixer

TiDE encodes all the lags together and decodes each lead with its own
known inputs. TSMixer alternates between mixing lags and mixing features.
Try both on the same holdout to learn which pattern fits the series.

Install the dependencies in the [neural guide](neural.md). This example
predicts five days of store demand with a promotion schedule published
before the start of the series. The first forecast block covers three
days. The second uses the first block's predictions and the remaining
two days of scheduled promotions.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

day = np.arange(96)
event = (day % 7 == 2).astype(float)
data = pd.DataFrame(
    {
        "unique_id": "store",
        "ds": pd.date_range("2025-01-01", periods=len(day)),
        "y": 60 + day / 10 + 15 * event,
        "event": event,
        "known_at": "2024-12-01",
    }
)
history, test = data.iloc[:-5], data.iloc[-5:]
settings = {
    "tide": {
        "num_encoder_layers": 2,
        "num_decoder_layers": 2,
        "decoder_output_dim": 6,
        "temporal_decoder_hidden": 8,
    },
    "tsmixer": {"num_blocks": 3, "ff_size": 8, "normalize_before": False},
}
for name, options in settings.items():
    recipe = forecast.neural(
        name,
        context=14,
        block_size=3,
        hidden_size=16,
        epochs=5,
        calendar=False,
        likelihood="gaussian",
        **options,
    )
    model = recipe.fit(history, known=["event"])
    prediction = model.predict(history, horizon=5, future=test.drop(columns="y"))
    error = test.y.to_numpy() - prediction.prediction.to_numpy()
    print(name, "MAE", round(np.abs(error).mean(), 3))
```

## TiDE

- `num_encoder_layers` and `num_decoder_layers` set the number of residual
  blocks in each stack. The defaults are two and one respectively. Each
  accepts an integer from 1 through 32.
- `decoder_output_dim` sets how many numbers the decoder produces for
  each lead. The default is `max(1, hidden_size // 4)`. The example
  produces 18 numbers per block and groups them into three sets of six.
- `temporal_decoder_hidden` controls the width of the network combining
  each set with the corresponding lead's features. It defaults to
  `hidden_size`. A separate linear projection adds the lag contribution.

## TSMixer

- `num_blocks` sets the number of time and feature mixing pairs, from 1
  through 32. The default is two.
- `ff_size` sets the hidden width for mixing features. It defaults to
  `hidden_size`, which also sets the width for mixing lags.
- `normalize_before=True` (default) normalizes the inputs to each mixing
  operation. With `False`, normalization follows each residual addition.
  Both apply layer normalization across the entire window of lags and
  features. Known future features enter through a linear adjustment at
  each forecast lead.

All widths must be positive integers. A saved model keeps these settings
when you reload it or fine-tune on new data. Start a new training run to
change the architecture.

## Settings for many hourly series

The defaults suit small daily tables. For a few hundred hourly series with a
forecast of two days, start from this recipe:

```python
recipe = forecast.neural(
    "tide",
    context=168,
    block_size=48,
    hidden_size=128,
    loss="mae",
    batch_size=1024,
    learning_rate=0.01,
    lr_schedule="cosine",
    lr_period=30,
    epochs=30,
    max_batches_per_epoch=60,
    calendar=False,
)
```

- `context=168` shows the network the same hours of the week before.
- `loss="mae"` fits the measure that ranks a leaderboard. Leave it out for
  sales with many zeros, because the median of such a series is often zero.
- Large batches allow the higher learning rate, and `lr_schedule="cosine"`
  lowers it to zero until the last epoch. Set `lr_period` to `epochs`.
- `calendar=False` takes less than half the training time. Keep the calendar if the hours
  of all series are in local time and matter beyond the last week.

The settings were chosen on every other hourly M4 series. On the 207 remaining
ones the mean absolute scaled error of three seeds was 0.740. With
`context=96`, 64 hidden units and the default loss it was 0.964.
