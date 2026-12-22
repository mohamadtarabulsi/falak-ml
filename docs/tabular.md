# Search tabular forecasts

`forecast.auto_tabular` compares regressors on the same rolling windows,
selects a blend and refits the models on the full training panel. It returns
a [Predictor](predictor.md) you can use for forecasting, evaluation and
updates. Run `python -m pip install "falak-ml[forecast]"` to run this example.

## Forecast two stores

Each store reports daily sales and visits. A promotion calendar is published
a week ahead. The second store opened later. Set aside the last two days from
each store before selecting a model.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from falak_ml import forecast

dates = pd.date_range("2025-01-01", periods=80)
days = np.arange(len(dates))
stores = []
for i, store in enumerate(("central", "west")):
    promo = (days % 10 == 0).astype(int)
    visits = 70 + 20 * i + 8 * np.sin(2 * np.pi * days / 7)
    rows = pd.DataFrame(
        {
            "unique_id": store,
            "ds": dates,
            "y": 12 + 0.4 * visits + 5 * promo + days / 8,
            "visits": visits,
            "promo": promo,
            "known_at": dates - pd.Timedelta(7, "D"),
            "area": 120 + 40 * i,
            "format": ("urban", "suburban")[i],
            "weight": np.where(days < 30, 0.5, 1.0),
        }
    )
    stores.append(rows.iloc[8 * i :])

data = pd.concat(stores, ignore_index=True)
test = data.groupby("unique_id").tail(2)
train = data.drop(test.index)
predictor = forecast.auto_tabular(
    train,
    horizon=2,
    families=["ridge", "extra_trees"],
    metric="mae",
    horizon_weight=(1.0, 2.0),
    past=["visits"],
    known=["promo"],
    static=["area"],
    categorical=["format"],
    sample_weight="weight",
    regression_options={"lags": (1, 2, 7), "windows": (7, 14)},
    windows=3,
    calibration_windows=5,
    seed=41,
)

future = test[["unique_id", "ds", "promo", "known_at"]]
print(predictor.leaderboard())
print(predictor.weights)
print(predictor.predict(future))
print(predictor.predict_intervals(future, level=0.8))
print(predictor.evaluate(test))

with TemporaryDirectory() as folder:
    path = Path(folder) / "stores.fv"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
    np.testing.assert_allclose(
        restored.predict(future).prediction,
        predictor.predict(future).prediction,
    )
```

The leaderboard measures validation performance. `evaluate(test)` measures
the separate two-day holdout. With five calibration blocks and two stores,
each lead has ten errors for estimating interval bounds. Those blocks follow
model selection, so they cannot change the blend weights.

- `past` uses observed numeric inputs released with the target. For delayed
  reports include `available_at`. Do not supply future visits.
- `known` uses plans published strictly before the forecast origin. For a
  plan available only one step ahead, set `known_by_horizon={2: ()}` here.
- `static` holds per-series numeric inputs. `categorical` one-hot encodes
  labels that stay constant within a series.
- `sample_weight` weights training examples. Choose the selection objective
  independently. Here `metric="mae"` measures absolute error in sales units.
  The example gives errors two days ahead twice the weight of next-day errors.
  The default [balanced ranking](ranking.md) also considers direction.
- `windows` counts validation origins. The nested `windows` in
  `regression_options` sets the lookbacks for rolling features.

## Choose the size of the search

Omit `families` for the default `preset="portable"`. It compares `ridge`,
`extra_trees`, `linear`, `random_forest`, `elastic_net` and `lasso`.
Linear models standardize input columns at each fit. All candidates pool
training examples across the series.

| Strategy | Training and forecasting |
| --- | --- |
| `stacked` | One regressor across leads, with the lead as a feature. |
| `direct` | A separate regressor for each lead from the same origin. |
| `recursive` | Feed predictions back into a one-step regressor. |

By default, one-step searches use only `direct`. Longer searches try all
compatible strategies. Observed inputs for multiple steps and per-lead
feature plans exclude recursion. Pass `strategies=["stacked"]` for one
fit per candidate per window. Blending is a separate step that uses
validation predictions. Set `ensemble_size=1` to select a single winner.

`rounds=1` uses the default configuration of each family. Higher values
try seeded alternatives for penalties, tree depths and other settings.
Ordinary least squares has just two intercept choices. Each round visits
all requested families before moving to the next strategy. `patience` and
`time_limit` can stop the search between candidates. Inspect
`predictor.search_report` for the number completed. The time limit excludes
final refits and calibration.

For a custom comparison, build the recipes with
`forecast.tabular_models(2, families=["ridge", "lasso"], rounds=3)` and
pass the resulting mapping to `Predictor.fit`. Give both calls the same
horizon, `past` and `known_by_horizon` settings.

## Include boosting

`preset="expanded"` adds `hist_gradient_boosting` and `gradient_boosting`
plus any installed `lightgbm`, `xgboost` and `catboost`. An explicit
`families` list overrides the preset. Requesting a missing package by
name raises an import error before training.

## Save a boosted predictor

```python
from falak_ml import forecast

model = forecast.auto_tabular(
    data, horizon=7, windows=3, families=["ridge", "hist_gradient_boosting"]
)
model.save("demand.falak")
loaded = forecast.Predictor.load("demand.falak")
print(loaded.predict())
```

The archive stores the training history, blend weights and every completed
candidate. Keep the file private if the training data is sensitive. The
built-in and optional boosting families above store their numeric splits,
leaf values and training settings. Prediction needs only the forecast
dependencies. To use `loaded.refit_full()` or `loaded.update(new_rows,
refit=True)`, reinstall the optional packages used to fit the candidates.
Use the same versions to reproduce training.

For an individual regression from `tabular_models` or `search_preset`, use
`forecast.save_regression(fitted, path)` and `forecast.load_regression(path)`.
The archive supports up to 256 boosted trees per estimator. Histogram
boosting uses the default limit of 31 leaves per tree, including when
`max_depth=None`. The other boosting recipes support trees up to depth 8.
Models with custom feature functions, custom objectives or categorical tree
splits are [stored as Python objects](persistence.md#save-any-model). XGBoost and
CatBoost exports use a temporary native JSON representation limited to
32 MiB per estimator. Loading reads validated numeric tables without
importing an optional engine or executing saved Python objects.
