# Forecast weekly totals with Holt-Winters

Run `python -m pip install "falak-ml[diagnostics]"` for the statsmodels
backend. Use `forecast.holt_winters` to compare point forecasts and
`holt_winters_samples` to simulate complete paths. Each path carries the
changing level, trend and seasonal state forward. Sum by path before taking
quantiles to estimate the range of a weekly total.

`forecast.model("holt_winters")` is another model. It uses
[the same smoothing rates](statistical.md#fit-the-smoothing-rates-to-your-data)
for every series and needs no extra package.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

t = np.arange(56)
history = pd.DataFrame(
    {
        "unique_id": "bakery",
        "ds": pd.date_range("2025-01-01", periods=len(t)),
        "y": 12 + 0.1 * t + np.sin(2 * np.pi * t / 7)
        + np.random.default_rng(4).normal(size=len(t)),
    }
)
options = dict(period=7, seasonal="add")
points = forecast.run(
    history, {"hw": forecast.holt_winters(**options)}, horizon=7, windows=3
)
print(points.future)
model = forecast.holt_winters_samples(bootstrap=True, seed=7, **options)
paths = forecast.probabilistic(history, {"hw": model}, horizon=7)
print(paths.groupby("sample").prediction.sum().quantile([0.05, 0.95]))
```

By default the simulator draws independent Gaussian innovations. Set
`bootstrap=True` to resample fitted residuals or `error="mul"` to use
relative errors. With `quantiles=(0.1, 0.5, 0.9)` the model returns
marginal quantiles at each date. The fitted parameters stay fixed during
simulation. Random draws use a local generator shared by all series in
sorted ID order. The model fits each series independently and accepts no
external regressors.

Choose `"add"`, `"mul"` or `None` for each component. The default is
an additive trend without seasonality. Multiplicative components require
positive targets. Relative errors also require positive fitted values.
Set `period` and `seasonal` together, with at least two full cycles per
fit. The simulator needs more observations than the number of fitted
parameters, even with fixed smoothing coefficients. The backend may need
additional history for initialization.

Use `fit_options` for smoothing coefficients and deterministic optimizer
settings. See the statsmodels documentation for
[model initialization](https://www.statsmodels.org/dev/generated/statsmodels.tsa.holtwinters.ExponentialSmoothing.html)
and [state simulation](https://www.statsmodels.org/dev/generated/statsmodels.tsa.holtwinters.HoltWintersResults.simulate.html).
