# Prophet, BATS and TBATS

For the original estimators, run
`python -m pip install '.[prophet,tbats]'` from the repository root. You can install either extra
separately. The example below tests each model on the same two weeks,
fitting one model per series at each weekly cutoff.

```python
from falak_ml import forecast

models = {
    "Prophet": forecast.prophet(weekly_seasonality=True),
    "BATS": forecast.bats([7], use_arma_errors=False, use_box_cox=False),
    "TBATS": forecast.tbats([7], use_arma_errors=False, use_box_cox=False),
    "Last week": forecast.model("seasonal", period=7),
}
rows = forecast.backtest(
    "examples/daily.csv", models, horizon=7, windows=2, step=7
)
print(forecast.scores(rows)[["model", "mae", "rmse"]].round(2))
```

## Choose the period and inputs

- [Prophet](https://facebook.github.io/prophet/docs/seasonality,_holiday_effects,_and_regressors.html)
  measures periods in days. Pass `country="US"` to add national holidays
  or `seasonalities=[{"name": "pay", "period": 14, "fourier_order": 3}]`
  to add a fortnightly cycle. Falak adds each known future feature as a
  regressor. For logistic growth, supply `cap` and, optionally, `floor`
  through the known features for the full history and forecast horizon.
- [BATS and TBATS](https://github.com/intive-DataScience/tbats) measure
  periods in observations and use only target history. BATS needs integer
  periods. TBATS supports fractional and multiple periods, for example
  `[7, 365.25]` for several years of daily data. Both use one worker by
  default. To search over ARMA errors and the Box-Cox transform, omit the
  two `False` settings in the example.

These builders produce point forecasts. For uncertainty bands, use
[calibration errors from earlier windows](asymmetric.md). To run without
the additional packages, see Falak's [decomposable model](decomposable.md)
and [harmonic regression](harmonic.md).
