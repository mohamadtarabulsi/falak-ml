# Weight training targets and choose inputs by horizon

A retailer may care most about high-volume days and know tomorrow's offer
but have no offer information for the day after. Specify both constraints
once for validation, final training and later refits.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=60)
train = pd.DataFrame({
    "ds": dates,
    "y": 30 + dates.day_of_week + 8 * (dates.day % 3 == 1),
    "offer": (dates.day % 3 == 1).astype(float),
    "known_at": dates - pd.Timedelta(1, "D"),
    "cost": np.where(dates.day_of_week >= 5, 3.0, 1.0),
})
inputs = {
    "known": ["offer"],
    "known_by_horizon": {2: []},
    "sample_weight": "cost",
}
predictor = forecast.Predictor(horizon=2, **inputs).fit(train, windows=2)
future = predictor.make_future_dataframe().assign(
    offer=[1.0, np.nan], known_at=[dates[-1], pd.NaT]
)
print(predictor.predict(future))

scores = forecast.backtest_staggered(
    train, forecast.regression(strategy="direct"), horizon=2, windows=2, **inputs
)
print(scores[["origin", "horizon", "prediction", "actual"]])
```

- Each weight travels with the **target** row by series and date. Supply
  finite nonnegative values for training and for `Predictor.update`, which
  keeps history for refitting. Predictions do not require a cost column.
  A weight of zero removes that target's contribution to the training loss.
  Its value can still appear in later lags. Reported errors stay unweighted.
- Weights work with regressions, neural models and the
  [Poisson, hurdle and negative binomial models](count-regression.md).
  `Predictor` rejects models that take no weights, such as `naive` or
  `ets`, and names the one to remove.
- Horizons start at 1 on the first requested date. Unlisted horizons use
  all `known` columns. An empty list suppresses them all on that horizon.
  Every selected value must have been released strictly before issue time.
  Supply complete known features in training history, since a date can serve
  different horizons across origins. For inputs published at different times,
  see [different features by horizon](horizon-features.md).
- Use direct or stacked regressions for horizon-specific inputs. With this
  option the default Predictor candidates use stacked regression. Staggered
  neural forecasts support training weights and use the same set of known
  inputs across all horizons.
- In `predict_staggered` and `backtest_staggered`, series may have different
  publication delays at the same origin. If a series has a one-period gap,
  its horizon 1 is two steps after the last released observation. With a
  horizon selection, Falak fits separate models per gap, each using eligible
  history from the whole panel, so that the intended inputs stay aligned.
