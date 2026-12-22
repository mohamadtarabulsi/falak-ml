# Explain a fitted regression forecast

Use `shap_values` to see how the inputs to a [fitted regression](regression.md)
move its prediction away from a typical training prediction. Contributions are
in the original target units. For a demand forecast, a contribution of +4
means that input adds four units relative to the chosen background.

## Explain the next three days

Keep the design returned by `preprocess_regression`. It provides the
reference observations for the explanation, even after updating or
[reloading](persistence.md) the fitted model.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = np.arange(84)
data = pd.DataFrame(
    {
        "unique_id": "store",
        "ds": pd.date_range("2025-01-01", periods=len(days)),
        "y": 100 + 0.5 * days + 15 * np.sin(2 * np.pi * days / 7),
    }
)
training = forecast.preprocess_regression(data)
fitted = training.fit()
effects = forecast.shap_values(fitted, training, horizon=3)

tomorrow = effects[effects.horizon == 1]
top = tomorrow.contribution.abs().nlargest(4).index
print(tomorrow.loc[top, ["feature", "value", "contribution"]])

by_forecast = effects.groupby(["unique_id", "ds", "horizon"])
recovered = by_forecast.base_value.first() + by_forecast.contribution.sum()
np.testing.assert_allclose(recovered, by_forecast.prediction.first())
```

The result has one row per forecast and feature. Count `base_value` once
per forecast. `value` shows the input to the estimator, so target lags may
be standardized. All indicators for a categorical feature move together and
the table shows the original category. `method` identifies the calculation
and `n_background` reports how many reference rows it used.

For known covariates pass the same `future=` table as for `fitted.predict`.
The usual publication checks apply. Direct models use a separate training
background for each lead. Stacked models include the lead as a feature. For
recursive models, a lag can be an earlier prediction. Each explanation
describes one prediction conditional on that path.

## Choose a background and a computation budget

The baseline is the mean prediction over a uniform sample without
replacement of up to `max_background=64` positive-weight training rows per
estimator. Weights affect fitting. Every sampled row has equal influence on
the baseline. For scaled panels the estimator baseline is converted back to
each forecast series' units. Use the original training design. Falak checks
its layout, row counts and cutoff, but cannot establish data provenance from
those checks alone.

For each subset of features, the prediction uses their forecast values and
takes the remaining values together from a reference row. Contributions
average the incremental effect of adding each feature across possible orders.
This is the interventional interpretation of
[SHAP](https://arxiv.org/abs/1705.07874). Mixing features can produce unusual
combinations of correlated lags. Interpret these effects as model behavior.
For a different question, such as the effect of changing an entire history
or a future input and forecasting again, use [forecast perturbations](shapley.md).

| Method | Calculation for the selected background |
| --- | --- |
| `linear` | Exact coefficient effects for supported linear models and standardization pipelines |
| `tree` | Exact leaf contributions for supported random forests, Extra Trees and compatible squared-error LightGBM models |
| `exact` | All subsets for other estimators with up to eight grouped inputs |
| `permutation` | Mean over `permutations=128` random feature orders for wider designs |

The seed defaults to zero. Increase the sample sizes and compare seeds when
individual contributions are sensitive to sampling. Each permutation
includes every feature, so the sum recovers the forecast even if individual
effects are approximate. Generic models must predict each row independently
and deterministically. Use an unwrapped `FittedRegression` here. Nonlinear
target transformations would require explaining the inverse transform too.
