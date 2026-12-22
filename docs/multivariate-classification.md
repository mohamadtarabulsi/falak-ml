# Forecast related categorical outcomes

A switch setting can help predict a downstream machine's next state. Put
both targets in the same daily table and declare the labels for each one.
The order of those labels fixes the order of the probability columns at
every forecast origin. Different targets can have different label types
and different numbers of classes.

## Fit and evaluate a pair of machines

In this example, a random switch determines the other machine's state two
days later. The switch log arrives one day late. At the first forecast
date the most recent released switch setting is exactly the one needed.
Check the forecasts at earlier origins before fitting on the full table.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=180)
switch = np.random.default_rng(100).choice(["on", "off"], len(dates))
state = np.full(len(dates), -9)
state[2:] = np.where(switch[:-2] == "on", 3, -9)
data = pd.DataFrame({
    "unique_id": "line-1",
    "ds": dates,
    "switch": switch,
    "state": state,
    "switch_time": dates + pd.Timedelta(days=1),
    "state_time": dates,
})
options = dict(
    classes={"switch": ("on", "off"), "state": (3, -9, 71)},
    releases={"switch": "switch_time", "state": "state_time"},
    lags={"switch": (1,), "state": (1, 2)},
    horizon=2,
    calendar=False,
)
history = forecast.backtest_multivariate_classification(
    data, windows=5, **options
)
for name, table in history.items():
    print(name, forecast.classification_scores(table, by=("horizon",)))

fitted = forecast.fit_multivariate_classification(data, **options)
daily = fitted.predict_proba()
print(daily["state"][["ds", "prediction", "prob_3", "prob_-9", "prob_71"]])
paths = fitted.sample_paths(seed=7, num_samples=500)
print(paths["switch"].head())
```

The first lead should be easy to predict. The second depends on a switch
setting that has yet to arrive. The emergency code 71 has no examples in
training, so its column is retained with probability zero. Choose the
vocabularies from the domain before testing to avoid learning the list of
possible labels from held-out observations.

## How the targets interact

Each classifier receives one-hot lags of every target. The lag list for
`switch` controls which switch values enter **both** classifiers. Lag 1
uses the latest fully released vector. All target columns must be observed
on the same rows in each series. If `releases` is supplied, map every
target to its publication column. The latest of those times and any shared
`available_at` must strictly precede the forecast origin. A slow source
therefore holds back newer readings of the other targets too.

By default each classifier also learns transitions between consecutive
forecast leads for its own target. Sample streams are independent across
targets given the inputs. Pairing samples by number cannot recover a
dependency between two future outcomes that share an unobserved shock.
For dependent outcomes with a small set of legal combinations,
[forecast joint states](joint-classification.md) to keep samples consistent.

Use the [class path options](class-paths.md) to include plans, past
measurements, static features, weights and chronological validation. Pass
one estimator or map each target to its own estimator. Inspect
`fitted.validation_report()` for per-target validation details. To try
different plans, attach the known inputs and `known_at` to
`fitted.make_future_dataframe()` and pass the result as `future=` to
either prediction method. The default logistic classifiers can be saved
individually with `fitted.models["state"].save("state.json")`.
