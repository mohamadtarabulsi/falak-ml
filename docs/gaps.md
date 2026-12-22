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
