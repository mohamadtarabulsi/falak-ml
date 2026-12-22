# Prophet, BATS and TBATS

For the original estimators, run
`python -m pip install ".[prophet,tbats,statsforecast]"` from the repository
root. You can install each extra separately. The example below tests each model
on the same two weeks, fitting one model per series at each weekly cutoff.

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

## Choose the engine for TBATS

`forecast.tbats` works with either of two packages. `engine="auto"`, the
default, takes the `statsforecast` extra if it is installed and fits your
settings, and the `tbats` extra otherwise.

| Engine | Use it for |
| --- | --- |
| `"statsforecast"` | Whole periods such as `[7]` or `[24, 168]`. It is much faster. |
| `"tbats"` | Periods such as 365.25, models without a period, and options such as `n_jobs=2`. |

```python
fast = forecast.tbats([7], engine="statsforecast")
original = forecast.tbats([7], engine="tbats")
```

With StatsForecast, Falak first decides whether a Box-Cox transform helps, then
compares the trends with ARMA errors. AutoTBATS repeats the ARMA search for both
choices of the transform. On monthly, daily and hourly test series, Falak took
1.1 to 1.4 seconds per series and Darts' `AutoTBATS` 1.8 to 2.9, with no
measurable difference in error. The tbats package took 17 to 20 seconds.

The two engines give slightly different forecasts, so a saved model keeps its
engine. Models saved before this choice existed go on with the tbats package.
`forecast.bats`, the model without trigonometric terms, always uses that package
and can take minutes.

## Get ranges, use more inputs, handle uneven dates

The builders on this page return one number per date.

- **Ranges from Prophet.** [`prophet_samples`](prophet-samples.md) returns
  paths or quantiles. On four public datasets its 80% ranges held only 47% to
  81% of the outcomes, so check them on past windows before you rely on them.
- **Ranges from TBATS.** Use
  [`statsforecast_quantiles`](statsforecast-models.md#check-interval-coverage)
  with `AutoTBATS`, or
  [calibrate any model on earlier windows](asymmetric.md).
- **Promotion patterns and settings per input.** See
  [Prophet terms](prophet-terms.md).
- **Prices or promotions for a model without inputs.** See
  [adjust_covariates](covariate-adjustment.md).
- **Series that end on different dates.** Use
  [`run_independent`](independent.md).
- **Missing days.** Use [`Predictor(max_gap=...)`](calendar-gaps.md).

To run without the additional packages, see Falak's
[decomposable model](decomposable.md) and [harmonic regression](harmonic.md).
