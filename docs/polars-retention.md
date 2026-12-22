# Limit Polars history after fitting

Use `keep_last_n` to cap the raw history in each series after training.
For example, a model with lags 1 and 3 and differences of orders 1 and 2
needs six rows per series to reconstruct its three most recent differences.
Training still sees the complete panel. The code below checks that predictions
match those from a model that keeps the original history, even after an update.

```python
import numpy as np
import polars as pl

from falak_ml import forecast


def panel(start, stop):
    return pl.DataFrame(
        [
            {
                "unique_id": name,
                "ds": t,
                "y": float((t * t + i * t) % 13 + t * 0.2 + 3),
            }
            for t in range(start, stop)
            for i, name in enumerate(("north", "south"))
        ]
    )


options = dict(
    freq=1,
    horizon=3,
    strategy="recursive",
    lags=(1, 3),
    differences=(1, 2),
    scale=True,
    freeze_scale=True,
    fitted=True,
)
training = panel(0, 60)
full = forecast.fit_polars(training, **options)
model = forecast.fit_polars(training, keep_last_n=6, **options)
assert model.checkpoint().height == 12
assert model.fitted_values()["ds"].min() == 54
for fitted in (full, model):
    fitted.update(panel(60, 61))
np.testing.assert_allclose(
    model.predict()["prediction"], full.predict()["prediction"]
)
assert model.checkpoint().height == 12
```

The same option works on `forecast.preprocess_polars(...).fit(keep_last_n=6)`
and on the final model from `forecast.polars_run(..., keep_last_n=6)`.
Backtest windows and feature release checks are unchanged. With
`fitted=True`, diagnostics retain all models and leads on the last six
distinct fitted target dates per series.

The cap persists through updates, history replacement, subset selection,
transfer, save and reload. The archive stores the prediction state and
retention setting. Export fitted diagnostics separately if you need them
after a reload. Some untransformed models already keep a shorter tail.

For rolling and seasonal features, count the full lookback including
the lag itself. Use the largest lookback across local and grouped features,
then add the sum of differencing periods. A smaller cap raises a validation
error. Scaling and Box-Cox parameters must stay frozen when dropping history.
For adaptive transforms, expanding statistics or exponentially weighted
means, choose `max_history` at training time and keep at least that many
rows, or leave `keep_last_n` unset. Changing `max_history` changes the
training window and can change predictions.
