# Choose a trend window for DLinear

DLinear splits the observed target into a moving average and the remainder,
fits a linear forecast to each part and adds the two forecasts. NLinear
learns one projection of the centered history. Try both when a longer
history might help explain a repeating pattern.

This example starts each target projection at the context mean, fits a
week-long smoother to daily data and scores the last seven days. Install
the neural dependencies from the [neural guide](neural.md).

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

day = np.arange(112)
data = pd.DataFrame(
    {
        "unique_id": "store",
        "ds": pd.date_range("2025-01-01", periods=len(day)),
        "y": 60 + day / 10 + 8 * np.sin(2 * np.pi * day / 7),
    }
)
history, test = data.iloc[:-7], data.iloc[-7:]
for name, width in (("nlinear", None), ("dlinear", 7)):
    recipe = forecast.neural(
        name,
        context=28,
        block_size=7,
        kernel_size=width,
        const_init=True,
        calendar=False,
        epochs=10,
    )
    model = recipe.fit(history)
    prediction = model.predict(history, horizon=7)
    error = test.y.to_numpy() - prediction.prediction.to_numpy()
    print(name, "MAE", round(np.abs(error).mean(), 3))
```

## Settings and edge behavior

- `kernel_size` is the DLinear window in observations. The default is
  `2 * min(12, context // 2) + 1`. Choose a positive integer up to
  `max(25, context)`. A width of one puts the full signal in the trend.
- Padding repeats the first and last observations of the input context.
  For width four the average at position `i` uses positions `i - 1` through
  `i + 2`, clipped at the context boundaries. For example, the trend of
  `[1, 3, 5, 7]` is `[2.5, 4, 5.5, 6.5]`. The calculation never reads
  a target beyond the input window.
- `const_init=True` gives every lag a weight of `1 / context` and starts
  the target biases at zero. For DLinear the two initial projections sum
  to the context mean. The model learns new weights during training.
  Calendar and other covariate effects have separate initial weights.
  Omit the setting to retain the standard random initialization.

When comparing settings, use multiple historical forecast origins for
selection and reserve a separate final period for evaluation. See
[neural training](neural.md) for continuation, transfer and sampling.
