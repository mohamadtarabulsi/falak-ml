# Forecast with TimesFM 2.5

Use Google's pretrained model on a regular series or a panel, with no training
step. Falak runs the [Transformers implementation](https://huggingface.co/docs/transformers/en/model_doc/timesfm2_5)
directly. From a source checkout, install the optional dependencies with
`python -m pip install "falak-ml[timesfm]"`. The first forecast downloads about
925 MB. Keep the same forecaster between calls to reuse its loaded weights.

## Compare with a seasonal baseline

This example compares median forecasts with the previous week's demand over
four historical weeks, then forecasts the next week. Replace `demand` with a
CSV path or a DataFrame containing your own `unique_id`, `ds` and `y` values.

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import (
    prepare, run, seasonal, timesfm_model, timesfm_quantiles,
)

days = np.arange(112)
demand = pd.DataFrame({
    "unique_id": "store-1",
    "ds": pd.date_range("2025-01-01", periods=len(days)),
    "y": 50 + days / 5 + 8 * np.cos(2 * np.pi * days / 7),
})
results = run(
    demand,
    {"weekly": seasonal(7), "timesfm": timesfm_model()},
    horizon=7,
    windows=4,
    ensemble=False,
    select=False,
)
print(results.leaderboard)
print(results.future)
```

## Get the model's quantiles

The runner calibrates intervals from past errors. For TimesFM's own quantiles,
call the model on a prepared window. Choose any distinct deciles from 0.1
through 0.9. Falak preserves the requested order and returns the model's
values without interpolating additional levels.

```python
panel = prepare(demand)
origin = panel.next_date
history, future = panel.window(origin, horizon=7)
predict = timesfm_quantiles(quantiles=(0.1, 0.5, 0.9))
rows = predict(history, future, freq=panel.freq)
print(rows[rows.ds >= origin].pivot(
    index=["unique_id", "ds"], columns="quantile", values="prediction"
))
```

If observations arrive late, the window includes the steps between the last
released observation and the forecast origin. The date filter removes those
steps from the displayed table. The default checkpoint supports up to 128
steps per forecast, including this gap.

## Reproduce a forecast

- Both factories use the [Apache-2.0 Google checkpoint](https://huggingface.co/google/timesfm-2.5-200m-transformers/tree/5a9806b9b291fad9233b5249d88263f1846304d3).
  To override the revision, pass a full commit hash as `revision`. To run
  offline, pass a trusted `pathlib.Path` to a directory containing
  `config.json` and `model.safetensors` for the same architecture. Falak uses
  the built-in model class and loads only safetensors weights.
- Each series uses its most recent 16,384 released target values at most.
  TimesFM ignores covariates. To compare directly with Transformers, set
  `forecast_context_len` to the retained history length rounded up to a
  multiple of 32. The padding length affects normalization.
- Falak runs in float32 on CPU with up to eight series per batch. Use
  `device="cuda"` for a compatible GPU or lower `batch_size` to save memory.
- By default, forecasts for a series with nonnegative history are clipped
  at zero, even if a different series in the batch has negative values.
  Use `truncate_negative=False` when a negative outcome is plausible.
