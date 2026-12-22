# Rank Polars forecasts by value and direction

Choose how much a wrong direction costs in the same units as the value
error. For a sales forecast, a penalty of two units makes a drop from
40% to 30% missed directions worth 0.2 units of mean absolute error (MAE).

```python
import polars as pl
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from falak_ml import forecast

sales = pl.DataFrame(
    {
        "unique_id": ["store"] * 100,
        "ds": range(100),
        "y": [50 + t // 3 + 8 * (t % 7 < 2) for t in range(100)],
    }
)
models = {
    "ridge": Ridge(),
    "trees": ExtraTreesRegressor(n_estimators=20, random_state=7),
}
settings = dict(
    freq=1,
    lags=[1, 7],
    horizon=[1, 3],
    horizon_weight=[3, 0, 1],
    windows=8,
    direction_penalty=2.0,
)
result = forecast.polars_run(sales, models, levels=[0.8, 0.5], **settings)
print(
    result.leaderboard.select(
        "model", "level", "mae", "miss_rate", "loss", "coverage"
    )
)

tuned = forecast.tune_polars(sales, models, **settings)
assert tuned.best_model == result.leaderboard["model"][0]
```

The comparison forecasts both models. [Tuning](polars-tuning.md) refits
the winner. Use a separate holdout to evaluate the selected model.

## Choose what wins

- Leave the ranking options unset to compare by MAE. Use
  `direction_penalty=0` to include direction diagnostics while still
  ranking by MAE.
- Choose `metric="rmse"` for larger penalties on large misses,
  `metric="smape"` for a symmetric percentage from 0 to 200, or
  `metric="wape"` for total absolute error divided by total absolute
  actuals. WAPE needs a nonzero denominator to rank models.
- Add `direction_penalty` to any of those metrics. Falak minimizes the
  metric plus the penalty times the fraction of missed directions.
  Alternatively, `direction=True` ranks by miss rate first and breaks
  ties with the value metric.
- Choose `metric="balanced"` for a weighted average of five scores
  between zero and one. The default weights are 35% for typical relative
  error, 30% for direction, 10% for bias within each series and lead,
  15% for large relative errors and 10% for the weakest lead. Pass
  `metric=forecast.Ranking(direction=0.65)` to adjust the relative
  weights. This score already includes direction.

## Check what counted

The backtest's `reference` is the last released target before each
origin. Compare both forecast and outcome with that value. Up, down and
flat are distinct, so predicting no change misses a move in either direction.

Give one horizon weight per lead through the largest requested lead.
Here each first-period forecast counts three times as much as a third-period
forecast. Zero weights exclude rows from scoring. Forecasts remain available
for every requested lead. [Training weights](polars-weights.md) affect the
fit independently.

The `n` column counts released rows with positive weight. With multiple
interval levels, each level gets one row per model and the same point
score. Coverage and mean width use the weights on the `n_intervals` rows
with both bounds available. Inspect those counts before comparing coverage.

Use [a blend](polars-blend.md) to combine the models under the same
ranking policy as new results arrive.
