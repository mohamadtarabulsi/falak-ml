# Forecast again with a fitted statistical model

A weekly retraining schedule can still produce fresh forecasts each day.
`fit_statsforecast` estimates a separate model for each series. Call
`predict` with the full updated history to move the forecast origin while
keeping the fitted parameters. Install the optional dependency with
`python -m pip install -e '.[statsforecast]'` from the checkout.

## Train once and evaluate two weeks

The example trains on the first eleven weeks for two stores. It predicts
week twelve, incorporates those sales when predicting week thirteen,
and uses all observed sales for the next seven days.

```python
import pandas as pd
from statsforecast.models import AutoETS

from falak_ml import forecast

sales = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
train = sales[sales.ds < sales.ds.max() - pd.Timedelta(days=13)]
model = forecast.fit_statsforecast(
    train,
    AutoETS(season_length=7, model="AAA"),
    quantiles=(0.1, 0.9),
)
checks = forecast.probabilistic(
    sales, {"weekly fit": model}, horizon=7, windows=2, step=7
)
next_week = model.predict(sales, horizon=7)
assert len(checks) == 2 * 2 * 7 * 2
assert len(next_week) == 2 * 7 * 2
print(next_week.head(4))
```

Omit `quantiles` to get a point forecast and use `forecast.run` for
evaluation. Score only origins at or after the initial fit. Falak checks
that the original dates, targets and training features remain unchanged.
Refit after a correction or a change in series membership.

## What the estimator receives

With the original history Falak calls the fitted estimator’s `predict`.
After new labels are published, it calls `forward` on the extended
history. Each call uses a copy of the original fit so successive forecasts
can run in any order. Estimators without `forward` need a new fit for new
observations. Use [one-shot statistical models](statsforecast-models.md)
to retrain at every forecast origin.

For an estimator with exogenous inputs, supply `known` in training
column order. Include `known_at` and append the future rows with empty
`y` values for every series. All features must be available strictly
before the forecast origin. Falak forecasts through late-label gaps and
returns only the requested dates.
