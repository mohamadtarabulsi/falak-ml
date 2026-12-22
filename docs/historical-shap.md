# Explain changes in forecasts over time

A missed sales forecast can come from an unusual recent observation or a
change in the way the model uses its inputs. Hold the fitted model and
training reference rows fixed to study how much each input contributed
on different issue dates.

## Explain a holdout with a reporting delay

Here the training data are available when the model is fitted. Each later
sales total arrives two days after its date. At the start of a day, exclude
even reports arriving at that exact instant. Forecasting today and tomorrow
then takes model leads three and four.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = np.arange(120)
sales = pd.DataFrame(
    {
        "unique_id": "store",
        "ds": pd.date_range("2025-01-01", periods=len(days)),
        "y": 100 + 0.5 * days + 15 * np.sin(2 * np.pi * days / 7),
    }
)
model = forecast.regression(
    strategy="direct", lags=(1, 7), windows=(), ewm=(),
    calendar=False, scale=False,
)
training = forecast.preprocess_regression(sales.iloc[:90], model, horizon=4)
fitted = training.fit()
test = sales.iloc[90:].copy()
test["available_at"] = test.ds + pd.Timedelta(2, "D")

effects = forecast.historical_shap_values(
    fitted, training, test, horizon=2, windows=12
)
assert set(effects.model_horizon) == {3, 4}
by_issue = effects.groupby(["unique_id", "origin", "ds", "horizon"])
recovered = by_issue.base_value.first() + by_issue.contribution.sum()
np.testing.assert_allclose(recovered, by_issue.prediction.first())

miss = (by_issue.actual.first() - recovered).abs().idxmax()
print(by_issue.get_group(miss)[["feature", "value", "contribution"]])
```

The group shows what raised or lowered the prediction on the largest miss.
These are contributions to the prediction. They do not establish a cause
for the error. The calculation adds the realized target and its publication
time only after producing the forecast.

With Matplotlib installed, compare a single lead across all issue dates.

```python
figure = forecast.plot_shap_summary(effects, horizon=1)
figure.canvas.draw()
```

Each dot marks a signed contribution in target units. Rows are ordered by
mean absolute contribution. Red indicates high input values relative to
other displayed observations of that feature. Blue indicates low values.
Categorical features are gray. Use `top=` to limit the number of rows.

## Align the dates

- Supply a complete regular continuation from `fitted.origin` to the same
  end date for every fitted series, with unchanged static features. The last
  issue is the latest with all requested outcomes. Set `step=7` on daily
  data to move the issues a week apart.
- Every issue uses the common uninterrupted history released strictly before
  that issue. A late report from one series holds back all series. Known
  future inputs must meet their `known_at` deadline at the actual issue.
- `horizon` counts from the issue date. `model_horizon` includes the gap
  since the released history ended. Fit enough direct or stacked leads for
  both the requested horizon and the longest delay. Sparse leads must also
  be available after shifting by each delay.
- No estimator is refitted and the supplied fitted model keeps its original
  state. In a recursive model a lag can contain a previous prediction. The
  explanation describes the estimator inputs at that step.
- Use the original training design as the background. Each estimator reuses
  its sampled reference rows across dates. See [single-issue explanations](shap_values.md)
  for the estimator requirements, exact methods and sampling controls.
