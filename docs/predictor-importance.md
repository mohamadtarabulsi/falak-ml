# Which inputs matter to a fitted forecast?

Suppose you can buy a more accurate promotion calendar for a group of
shops. First check how much the existing model relies on knowing the right
promotion for each shop and date. Reserve the next forecast horizon, then
compare the error on the real calendar with the error on shuffled calendars.

## Measure a frozen model

This example creates daily sales for 20 shops. The calendar is announced
a week in advance. We withhold the last three days of sales for scoring.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=60)
shops = [f"shop-{i:02d}" for i in range(20)]
orders = pd.MultiIndex.from_product(
    [shops, dates], names=["unique_id", "ds"]
).to_frame(index=False)
rng = np.random.default_rng(24)
orders["promo"] = rng.integers(0, 2, len(orders))
orders["known_at"] = orders.ds - pd.Timedelta(7, "D")
orders["size"] = np.repeat(rng.uniform(1, 5, len(shops)), len(dates))
orders["y"] = (
    15 * orders["size"] + 20 * orders.promo + rng.normal(0, 3, len(orders))
)

holdout = orders.ds >= dates[-3]
predictor = forecast.Predictor(
    3, known=["promo"], static=["size"], metric="mae"
).fit(
    orders[~holdout],
    models={"linear": forecast.regression(strategy="direct")},
    windows=2,
)
report = predictor.feature_importance(
    orders[holdout],
    model="linear",
    features=["promo", "size"],
    repeats=20,
    seed=41,
    subsample_size=10,
    relative=True,
    confidence_level=0.95,
)
print(report[["feature", "importance", "ci_lower", "ci_upper", "repeats"]])
```

A relative importance of 0.25 means the shuffles raised the model's loss
by 25% on these shops and dates. A negative value means the changed inputs
reduced the loss. Investigate the calendar and repeat on other origins
before changing your feature set. Shuffling correlated variables can create
unusual combinations, so the estimate alone cannot tell you how much a
calendar upgrade would improve sales forecasts.

## Keep the comparison fair

- Provide every row from `predictor.make_future_dataframe()`, observed
  targets and any required known inputs. Leave `y` blank where the outcome
  is unknown, so that row is not scored. Predictions use the original
  fitted models. Outcomes enter only when scoring. Each allowed future
  input must have been published strictly before the forecast origin.
  Validation covers the full horizon even for shops left out of a sample.
- `subsample_size` caps the number of **whole series** selected without
  replacement. Every selected series keeps every lead. All features use
  the same sample, unmodified baseline and model. Omit `model` to evaluate
  the ensemble with its original weights. Joint models keep all series
  for prediction. Only sampled series have inputs perturbed and losses
  scored, so the other series retain their actual plans.
- `method="permutation"` shuffles eligible known values across selected
  shops and dates. Past inputs shuffle the last released value per shop.
  Static and categorical features shuffle across shops, preserving each
  category's entire encoding. With one shop the latter shuffles have no
  effect. The seed makes the sample and draws reproducible across feature
  orderings. Features of equal shape share permutation indices.
- Models fitted to single series and pretrained models only receive the known
  inputs. A past, static or categorical input that no voting model receives
  gets an importance of 0 without a new forecast.
- `method="replacement"` runs once per input. The training history supplies
  the numeric median or most common category, even on a sampled holdout.
- Set `time_limit` in seconds to limit work on wide panels. The timer starts
  after preparation, includes baseline scoring and checks elapsed time
  after each **complete** round over all features. At least one round
  finishes, so the call can exceed the limit. For exact replay, use the
  returned `repeats` without a time limit and keep the seed and inputs fixed.

## Read the result

| Columns | Meaning |
| --- | --- |
| `baseline`, `perturbed`, `metric` | Original and mean perturbed losses in the same units as the [primary evaluation metric](predictor.md#measure-what-a-fitted-model-uses). |
| `importance`, `relative` | Mean paired loss increase. With `relative=True`, divide each increase by the original loss. A zero baseline requires absolute scores. |
| `n_series`, `n_rows`, `n_values` | Number of sampled series, scored rows and eligible input values. |
| `repeats`, `stopped_early` | Completed draws per feature and whether the timer stopped the run early. |
| `stddev`, `standard_error` | Population spread of the changes and estimated standard error of their mean, using sample variance for the latter. |
| `ci_lower`, `ci_upper`, `confidence_level` | Approximate two-sided Student's t interval for the mean change across independent shuffles. |

The interval describes **shuffle variability on this fixed sample**.
Future forecast uncertainty, the choice of shops and variation across
forecast origins fall outside its scope. With one draw, the observed
spread is zero and the standard error and interval are missing. Increase
`repeats` to reduce Monte Carlo noise.
