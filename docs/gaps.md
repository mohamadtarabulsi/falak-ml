# Forecasting coverage

Start with the [migration guide](migration.md) to match an existing
forecasting workflow. The following checks help decide where to test
your own data before replacing a production system.

| Question | Check |
| --- | --- |
| Will the same estimator give the same values? | The [global regression comparison](compare-global.md) matches ridge forecasts across 773 weekly and hourly series. Other estimators, defaults and training recipes can differ. |
| Does the series contain gaps or run on its own calendar? | Review [missing periods](calendar-gaps.md), [independent calendars](independent.md) and [staggered inputs](staggered.md). Decide what an absent observation means before filling it. |
| Is every feature available when the forecast is made? | Check [release times](forecast-exogenous.md) and [future rows](future.md). Evaluate each origin against the information available then. |
| Can a saved fit move to production? | Check the supported model families in [Predictor](predictor.md) and [persistence](persistence.md). Reload and predict with the deployment environment before switching. |
| Which hardware and weights do I need? | Each [checkpoint guide](forecast-catalog.md#pretrained-models) lists its supported versions. Test the intended checkpoint, device, context length and forecast horizon. |
| Can I reproduce a benchmark? | Run the [validation protocol](compare-global.md) in a separate environment. Keep the initial training data, origin schedule and scoring rules fixed. |

Falak implements its own forecasting interfaces. A similar model name
does not guarantee the same defaults, optimizer, supported inputs or
saved model format. When migrating an existing model, keep its original
predictions and compare them using the [evaluation guide](evaluation.md).

## We test for these known forecasting mistakes

People who use other forecasting libraries reported the mistakes below. We
repeated each one on December 23, 2026 with the version in the table, then
wrote [tests](../tests/test_forecast_known_mistakes.py) that fail if Falak
does the same. Each link leads to the original report, which also shows
whether it has been fixed since.

| Report | What went wrong | What Falak does |
| --- | --- | --- |
| [MLForecast 1.1.0, 733](https://github.com/Nixtla/mlforecast/issues/733) | With a scaled target, a forecast of 100 that was always exact got a range of 54 to 146. | The range is as narrow as the errors were, with or without scaling. |
| [MLForecast 1.1.0, 805](https://github.com/Nixtla/mlforecast/issues/805) | With `refit=False`, 80% ranges held as few as 38% of the results, because the errors came from rows that the model had been trained on. | Ranges come from later rows than the model was trained on. |
| [MLForecast 1.1.0, 819](https://github.com/Nixtla/mlforecast/issues/819) | A future row that was there twice moved the inputs of the next day, without an error. | It stops and names the row. |
| [Darts 0.48.1, 3436](https://github.com/unit8co/darts/issues/3436) | With positions counted from the forecast date, a test on past dates counted from the end of the data. | A test on past dates gives the forecast that you would have got on each date. |
| [Darts 0.48.1, 3426](https://github.com/unit8co/darts/issues/3426) | A hole in an input was filled with a line to the value after it, which was not known yet. | A hole takes the value before it. |
| [StatsForecast 2.1.1, 1391](https://github.com/Nixtla/statsforecast/issues/1391) | Missing hours were skipped without a word, so the daily pattern moved. | It stops and names the first missing hour. [Fill gaps](calendar-gaps.md) on purpose. |

These tests cover the reported cases. They don't show that Falak is free of
other mistakes.
