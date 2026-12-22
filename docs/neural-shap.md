# Explain a neural forecast in its original units

When a model predicts fewer rentals than usual, which inputs pulled the
prediction down? `neural_shap_values` decomposes each point forecast into
a reference value plus signed contributions from recent observations,
scheduled inputs and other features. It uses the frozen model's full
prediction path, including any intermediate predictions.

## Explain the last three days of the bike-sharing dataset

Install the [neural dependencies](neural.md). The example downloads the
[daily bike-sharing series](datasets.md), reserves the last three days and
fits a small network. Grouping lags by week keeps the calculation small.
With two groups, the algorithm evaluates both orders in which the two
weeks could replace their historical counterparts.

```python
import numpy as np
from falak_ml import forecast

data = forecast.load_dataset("bike_sharing")
train, test = data.iloc[:-3], data.iloc[-3:]
model = forecast.neural("gru", context=14, block_size=2, epochs=2)
fitted = model.fit(train)
report = forecast.neural_shap_values(
    fitted, train, horizon=3, lag_block=7, max_background=16, seed=3
)
print(report[["ds", "feature", "contribution"]].round(1))

daily = report.groupby("ds").first()
daily["explained"] = daily.base_value + report.groupby("ds").contribution.sum()
daily["actual"] = test.set_index("ds").y
print(daily[["base_value", "explained", "prediction", "actual"]].round(1))
np.testing.assert_allclose(daily.explained, daily.prediction)
assert daily.additivity_error.abs().max() < 1e-6
```

`lag_1_7` refers to the seven most recent observed dates.
On a CPU run, the December 30 reference was 4,224.7 rentals. The most
recent week contributed −1,969.4 and the prior week −83.9, giving a
prediction of 2,171.4 rentals. The actual count was 1,796. The two
contributions explain the prediction, leaving a forecast error of 375.4
rentals. Results can vary by device.

The third prediction uses earlier predictions as inputs. Each
replacement reruns those earlier steps, so the third day's explanation
includes indirect effects. The held-out counts enter only the final
comparison.

## Choose a meaningful reference

- With `background="series"` each ID draws from its own earlier observations.
  The calendar and static features remain fixed. With no scheduled inputs,
  a reference requires a full context ending at least one observation
  before the current history ends.
- With `background="pooled"` reference windows can come from any supplied
  ID. Longer histories supply more windows. Static fields become separate
  groups, with all indicators for a categorical field replaced together.
  Choose related series with comparable units.
- Pass the same `history`, `horizon` and `future` as for
  [panel prediction](neural-panel.md). Each scheduled field has two groups,
  `known_history` and `known_future`. Past-only features enter as a single
  observed path per field. Calendar features and observation masks stay
  fixed. Combine `role` and `feature` to identify each contribution.
- A scheduled field needs reference windows covering the context plus
  all future steps, including any skipped or intermediate dates. In
  staggered panels, `bridge` counts intermediate steps to reach the shared
  origin. With an output shift, `horizon` starts at one plus the shift.
  All observations and planned values must have been released strictly
  before the forecast origin.

The baseline (`base_value`) averages the model's predictions after replacing
the selected groups with values from the same sampled window.
`n_background` counts windows sampled without replacement, up to
`max_background`. Windows can overlap. `background_std` describes how much
the predictions vary across these references. Use
[forecast samples](neural-panel.md#simulate-paths-through-the-gap) for
predictive uncertainty.

## Control cost and interpret the diagnostics

`method="auto"` enumerates all coalitions through six groups. Request
`method="exact"` for up to ten groups. Otherwise auto samples feature
orders, controlled by `permutations` and `seed`. Increase `lag_block` to
reduce the group count. `evaluations` counts distinct input combinations
run per series, including the original forecast. One evaluation covers
all leads. With two groups and 16 windows this takes 49 forecast paths.

`additivity_error` is prediction minus baseline minus the sum of the
contributions. It checks arithmetic even when sampling feature orders.
Change the seed and raise the number of windows and permutations to check
whether individual effects are stable. Mixing correlated inputs can
produce unusual combinations. These attributions describe the fitted
model's response to replacements and cannot identify causal effects.

This helper works with `FittedNeural` point predictions, including
[restored networks](neural-panel.md). Joint multivariate networks and
individual probabilistic draws are outside its scope.
