# Prophet, BATS and TBATS

For the original estimators, run
`python -m pip install ".[prophet,tbats]"` from the repository root. You can install either extra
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
  Holidays fall on local days, so give `ds` in local time without a time
  zone. Falak reads dates with a zone in UTC, where midnight in Riyadh is
  21:00 of the day before. Prophet with holidays then stops and asks you to
  remove the zone with `data["ds"].dt.tz_localize(None)`. For hourly data in a
  zone that changes its clock, leave out `country` and add
  [event or holiday columns](events.md) made with
  `timezone="America/Chicago"` as known inputs.
- [BATS and TBATS](https://github.com/intive-DataScience/tbats) measure
  periods in observations. BATS needs integer periods. TBATS supports
  fractional and multiple periods, for example `[7, 365.25]` for several
  years of daily data. Both ignore known inputs, so you can compare them with
  Prophet on the same table. To use the inputs, pass
  `forecast.adjust_covariates(forecast.tbats([7]))`, which fits a regression
  on them first. Both use one worker by default. To search over ARMA errors
  and the Box-Cox transform, omit the two `False` settings in the example.

These builders produce point forecasts. For uncertainty bands, use
[calibration errors from earlier windows](asymmetric.md). To run without
the additional packages, see Falak's [decomposable model](decomposable.md)
and [harmonic regression](harmonic.md).
