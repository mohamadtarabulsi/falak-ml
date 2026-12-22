# Recalibrate quantiles at each forecast origin

A model can systematically undershoot at one lead and overshoot at another.
Use `recalibrate_quantiles` to learn a separate signed adjustment for every
model, series, lead and quantile from earlier forecast errors. The same
function works for [historical or live quantile forecasts](probability.md).
For an interval calibrated as a pair, see [conformalized quantile
regression](cqr.md).

## Backtest the correction and apply it to the next forecast

This small example fits three constant quantiles at each of twelve daily
origins. Replace the estimator with your own quantile model for real data.

```python
import numpy as np
import pandas as pd
from sklearn import dummy

from falak_ml import forecast

frame = pd.DataFrame(
    {"ds": pd.date_range("2023-01-01", periods=82), "y": np.arange(82) % 7}
)
model = forecast.quantile_regression(
    (0.25, 0.5, 0.75),
    estimator_factory=lambda q: dummy.DummyRegressor(
        strategy="quantile", quantile=q
    ),
)
models = {"reg": model}
raw = forecast.probabilistic(frame, models, horizon=2, windows=12, step=1)
rolling = forecast.recalibrate_quantiles(raw, window=4, stride=2)
print(forecast.recalibration_scores(rolling, by=("horizon",)))

live = forecast.probabilistic(frame, models, horizon=2)
upcoming = forecast.recalibrate_quantiles(raw, live, window=4, stride=2)
columns = ["horizon", "quantile", "raw_prediction", "prediction", "n_calibration"]
print(upcoming[columns])
```

Each first lead has seven scored origins per quantile and each second lead
has six. The second lead waits one extra day for its first outcome. A positive
`pinball_gain` means that the correction reduced average quantile loss on
those same observations. Compare `coverage` and `raw_coverage` to the target
quantile. For example, at 0.75 the goal is for about 75% of outcomes to fall
at or below the prediction. Pass `by=("unique_id", "horizon")` to check
individual series. Rows still waiting for calibration are excluded from both
scores. In this example the first lead’s median improves by 0.036 in
pinball loss, while the second lead’s median worsens by 0.042. Check each
lead before deciding where to apply the correction.

## Which observations count?

- Supply genuine out-of-sample forecasts and the time each outcome became
  usable in `available_at`. With one argument the function replays history.
  Only outcomes released strictly before the current `origin` are eligible.
- With a second argument, keep the last historical target date before the
  earliest new origin. The second frame can contain live forecasts or a
  labeled holdout. Its outcomes never enter calibration. Delayed historical
  labels can enter once released. Use the same model names and quantile
  levels in both frames.
- Work backward from the latest eligible release, breaking ties by forecast
  origin. With `stride=2`, take the latest, third latest, fifth latest and
  so on. `window=4` keeps at most four of these errors per series, model and
  lead. `n_calibration` records the count and `calibration_end` records the
  last selected release.

## How corrections work

For quantile `q`, sort the `n` signed errors `actual - raw_prediction`.
Below the median take the one-based rank `floor((n + 1) * q)`. Above it use
`ceil((n + 1) * q)`. At 0.5 use the sample median, averaging the middle pair
when needed. If any rank is unavailable or `n < min_count`, the entire grid
stays raw with `calibrated=False` and missing offsets. The quartiles need at
least three errors, the 10th and 90th percentiles need nine, and the 5th and
95th need nineteen. Choose a window large enough for your outer levels.

The signed `offset` is added to `raw_prediction`. If the adjusted levels cross,
the function sorts them into increasing order and sets `rearranged=True`.
Use the final `prediction` column for decisions and scoring. Reordering,
serial dependence and drift can change coverage. Choose settings on past
origins and check the final choice on a separate holdout.
