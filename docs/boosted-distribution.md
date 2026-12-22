# Joint horizon and distribution forecasts with trees

Use `boosted_joint` when one forecast should predict an entire horizon from
a shared set of tree splits. Use `boosted_quantiles` or `boosted_samples`
to estimate the uncertainty of each prediction.

Install the forecasting extra and your chosen CPU engine. The example uses
CatBoost. To use XGBoost, install `xgboost>=2.0` and set `engine="xgboost"`.
The Gaussian option requires CatBoost.

```sh
python -m pip install "falak-ml[forecast]" 'catboost>=1.2'
```

## Backtest a delivery schedule

Suppose daily counts are released a day late and staffing plans are fixed
ten days ahead. Use a new fit for each origin and provide the dates on
which each input became available.

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import (
    backtest,
    boosted_joint,
    boosted_quantiles,
    boosted_samples,
    probabilistic,
)

dates = pd.date_range("2025-01-01", periods=90)
staff = np.where(dates.day_of_week < 5, 8, 4)
data = pd.DataFrame({
    "unique_id": "depot",
    "ds": dates,
    "y": 3.0 * staff + np.arange(len(dates)) % 5,
    "available_at": dates + pd.Timedelta(1, "D"),
    "staff": staff,
    "known_at": dates - pd.Timedelta(10, "D"),
})
config = dict(known=["staff"], windows=2, horizon=3, freq="D")
point = backtest(data, {"schedule": boosted_joint(rounds=20)}, **config)
bounds = probabilistic(
    data, {"counts": boosted_quantiles((0.1, 0.5, 0.9), rounds=20)}, **config
)
draws = probabilistic(
    data, {"counts": boosted_samples(samples=32, rounds=20)}, **config
)
print(point[["origin", "ds", "horizon", "prediction", "actual"]])
print(bounds.groupby("quantile").prediction.mean())
print(draws.groupby("ds").prediction.std())
```

For each origin the runners keep only released history. A publication
delay adds bridge steps before the requested horizon. In this example the
joint model predicts four steps and the runner scores the final three.
Training rows require a complete vector of labels in the released fold.
The model uses lags and observed inputs available at the historical cutoff
and every lead's scheduled inputs known strictly before that cutoff. If
one plan was unavailable, the whole vector is excluded. Each row can use
the schedule for the whole horizon, including later days known in advance.

CatBoost uses [MultiRMSE](https://catboost.ai/docs/en/concepts/loss-functions-multiregression).
XGBoost uses its experimental [multi-output trees](https://xgboost.readthedocs.io/en/stable/tutorials/multioutput.html).
The outputs correspond to leads of one series, with training pooled across
series. Each series is learned as its distance from its own average, in units
of its own spread, so stores of any size share the same trees. Pass
`scale=False` to learn the raw values, for example when only a few series
matter and they are the largest. Longer horizons increase the feature width
and reduce the number of complete training rows. The recipes expect an aligned panel and refit on
each call. For repeated predictions, train once with `fit` below.

## Reuse one fit for intervals and samples

The distribution recipes stack lead-specific training rows. Each row
needs only its own target and features. A single fit estimates all
requested levels with [CatBoost MultiQuantile](https://catboost.ai/docs/en/concepts/loss-functions-regression)
or [XGBoost quantile regression](https://xgboost.readthedocs.io/en/stable/python/examples/quantile_regression.html).
Use at least two levels. Falak sorts predictions at each date to repair
crossings. Sampling interpolates between fitted quantiles and clamps
both tails to the outer levels.

For a Gaussian fit, CatBoost learns the conditional mean and log standard
deviation with `RMSEWithUncertainty`. The following example continues
above, using only released targets and including one bridge day.
Direct calls require you to supply a regular history and future grid with
already released inputs. Prefer the runners for automatic cutoff checks.

```python
history = data.iloc[:-4][["unique_id", "ds", "y"]]
future = data.iloc[-4:][["unique_id", "ds"]]
recipe = boosted_quantiles(likelihood="gaussian", rounds=20)
result = recipe.distribution(history, future, freq="D")
print(result.parameters[["ds", "mean", "scale"]].tail(3))
print(result.quantiles().tail(9))
print(result.samples(samples=64, seed=42).tail(192))
```

These samples are independent marginal draws. Matching sample numbers
across dates does not capture temporal dependence. Evaluate empirical
coverage on held-out dates before using the intervals for decisions.

## Save the trees and forecast without retraining

All three recipes support a reusable CPU fit. Here the first day after the
last observed count is still unpublished. Forecast four days to cover the
bridge day and the three requested dates. Retain the release timestamps
so the training rows respect the same publication delay.

```python
from falak_ml.forecast import FittedBooster

history = history.copy()
history.attrs["forecast_releases"] = tuple(data.available_at.iloc[:-4])
fitted = recipe.fit(history, horizon=4, freq="D", bridge=1)
fitted.save("daily.json")
restored = FittedBooster.load("daily.json")
forecasts = restored.predict(history, future)
print(forecasts.loc[forecasts.ds > future.ds.min()])
print(restored.distribution(history, future).parameters.tail(3))
```

Supply a fresh aligned history and future grid at the same or a later
origin. The fit stores the trees and feature schema, so it needs the lag
history again to construct each prediction. Include only the ID, time,
historical target and any numeric known covariates. Use matching covariate
names in both frames. Set `forecast_known_at` in each frame's `attrs` to
the row-aligned release times when available. Every input must be public
strictly before the first requested day. Without release metadata, callers
must enforce this constraint before passing data to the model.

The file also keeps the average and spread of every fitted series, so a
short recent history is enough later. A series that is new to the model is
measured on the history you pass for it. Pass all of it.

The versioned JSON file stores validated numeric tables. Only training
requires the chosen engine. Loading and inference use Falak and NumPy
without a native model loader or pickle. Use artifacts from a trusted
producer since the format cannot verify model provenance.

All three recipes accept more training parameters by their name in the
engine, for example `params={"l2_leaf_reg": 10}` for CatBoost or
`params={"min_child_weight": 5}` for XGBoost. The file keeps them. Set the
number, depth and outputs of the trees with `rounds`, `depth` and
`quantiles`, since the limits below depend on them.

Reusable fits allow up to 256 rounds, depth eight, 128 outputs, 4,096
features, 10,000 draws and 1,024 steps including the bridge. The worst-case
expanded tree count is capped at 1.5 million nodes and each serialized
model at 64 MiB. Reduce depth or rounds for wide outputs.
