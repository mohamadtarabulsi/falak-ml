# Forecast outcomes that must agree

A pump can be on with no flow. A switched-off pump cannot deliver water.
Two classifiers can learn accurate probabilities and still produce
impossible pairs when sampled independently. Fit one classifier over the
allowed combinations when the list is small and known in advance.

## Compare joint and independent scenarios

This experiment simulates 120 daily readings. The meter arrives one day
after the switch log. Both models use only fully released readings.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

states = {
    "idle": {"pump": "off", "rate": 0},
    "active": {"pump": "on", "rate": 8},
    "jam": {"pump": "on", "rate": 0},
}
rng = np.random.default_rng(202)
labels = rng.choice(list(states), 120)
data = pd.DataFrame([states[name] for name in labels])
data["ds"] = pd.date_range("2025-01-01", periods=len(labels))
data["switch_time"] = data.ds
data["meter_time"] = data.ds + pd.Timedelta(days=1)

options = dict(
    horizon=3,
    releases={"pump": "switch_time", "rate": "meter_time"},
    lags=(1, 2),
    calendar=False,
)
joint = forecast.fit_joint_classification(data, states=states, **options)
separate = forecast.fit_multivariate_classification(
    data, classes=joint.classes, **options
)

for name, model in [("separate", separate), ("joint", joint)]:
    paths = model.sample_paths(num_samples=4000, seed=7)
    pump, rate = paths["pump"], paths["rate"]
    off = pump.prediction.eq("off")
    flowing = rate.prediction.ne(0)
    print(name, (off & flowing).sum(), "invalid pairs out of", len(pump))
```

On this simulated run the separate samplers generated 1,593 impossible
pairs out of 12,000 (13.3%). The joint sampler generated zero. The example
checks consistency with physical constraints. Use the scores below to
evaluate accuracy.

Within a series, the joint sampler draws a single state per date and sample.
Match the output tables on `unique_id`, `ds` and `sample`. By default each
lead after the first also conditions on the previous simulated state.
Use `chain=False` for independent leads with the same within-date rules.
Separate series have separate draws.

## Inspect probabilities and score earlier forecasts

```python
daily = joint.predict_proba()
print(daily[["ds", "prediction", "prob_idle", "prob_active", "prob_jam"]])
pump_on = joint.predict_marginals()["pump"]["prob_on"]
np.testing.assert_allclose(pump_on, daily.prob_active + daily.prob_jam)

history = forecast.backtest_joint_classification(
    data, states=states, windows=5, **options
)
for name, table in history.items():
    print(name, forecast.classification_scores(table, by=("horizon",)))
path_loss = history["joint"].groupby(["unique_id", "origin"])[
    "conditional_log_loss"
].sum()
print(path_loss)
```

The joint prediction selects the most probable legal state. Decode it with
`states[label]` when making a single decision. Each marginal prediction
selects its own most probable value. Those separate choices can disagree.
Marginals sum over the relevant states exactly. The conditional losses use
earlier realized outcomes to score the **observed path**. The probabilities
shown for each date integrate over those earlier outcomes.

## Choose a domain and inputs

- Declare 2 to 64 distinct combinations before evaluation. Give every state
  the same target names. Reserve `joint` for the joint backtest. Use only
  text or only integer labels within each vocabulary, including state names.
  Each target needs at least two possible values. An allowed state unseen
  in training has zero predicted probability.
- Supply complete observed vectors and a regular grid per series. All target
  clocks and any shared `available_at` must precede the forecast origin.
  A release at the origin is too late. A partial observation or an undeclared
  combination raises an error.
- Use [individual classifiers](multivariate-classification.md) for large
  domains or different lag settings by component. The joint model uses
  one lag list on the state, and transition costs grow quadratically with
  the number of states.
- Pass the same covariate and estimator settings as `fit_classification`.
  For planned inputs, attach their values and `known_at` to
  `joint.make_future_dataframe()` and pass that table as `future=` at
  prediction time.
