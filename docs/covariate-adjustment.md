# Adjust a forecast for promotions or other known effects

Use `adjust_covariates` when you want to keep a forecaster you like and give
it access to prices, scheduled promotions or store attributes. The wrapper
learns a shared relationship between these inputs and the target, forecasts
the residuals, then adds back the estimated effect for each future date.

Use [`covariate_regression`](covariate-lags.md) when you want one regression
with explicit offsets for each input, including observed past variables.

## Compare weekly forecasts with and without promotions

This example creates an artificial weekly pattern with a promotion every
five days. The promotion schedule is published four weeks ahead. The sales
figures arrive two days late.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=98)
promo = (np.arange(len(dates)) % 5 == 0).astype(float)
data = pd.DataFrame(
    {
        "unique_id": "store",
        "ds": dates,
        "available_at": dates + pd.Timedelta(2, "D"),
        "known_at": dates - pd.Timedelta(28, "D"),
        "promo": promo,
        "y": 20 + dates.day_of_week + 8 * promo,
    }
)
weekly = forecast.seasonal(7)
errors = forecast.backtest(
    data,
    {"weekly": weekly, "adjusted": forecast.adjust_covariates(weekly)},
    horizon=7,
    windows=4,
    known=("promo",),
)
absolute = (errors.actual - errors.prediction).abs()
print(absolute.groupby(errors.model).mean())

paths = forecast.probabilistic(
    data,
    {
        "adjusted": forecast.adjust_covariates(
            forecast.npts_samples(period=7, num_samples=100, seed=1)
        )
    },
    horizon=7,
    windows=1,
    known=("promo",),
)
print(paths.groupby("ds").prediction.quantile([0.1, 0.5, 0.9]))
```

## Choose inputs and a regressor

- Supply at least one numeric `known` column or a series attribute through
  `static` (numeric) or `categorical` (one-hot encoded). Include known inputs
  for every date from the last released observation through the horizon.
  Each publication must precede the forecast origin.
- By default the wrapper standardizes each target series on its training
  history and fits ridge regression on standardized features. Use
  `scale=False` to retain level differences between stores when fitting
  static effects. Set `estimator=` to a cloneable scikit-learn regressor
  to model nonlinear effects or interactions.
- Choose a residual forecaster that supports signed values. Count models
  require nonnegative targets. The residual forecaster sees only the series
  identifiers, timestamps and historical residuals.

The regressor refits at every backtest origin using released training data.
Its in-sample residuals depend on the whole training window. Measure accuracy
and interval coverage on held-out dates. Quantile and sample forecasts
condition on the fitted covariate effect and the supplied schedule. They do
not propagate uncertainty about that effect or changes to the schedule.

The [AutoGluon TimeSeries model guide](https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-model-zoo.html)
describes the related `covariate_regressor` workflow. Falak uses scikit-learn
directly.
