# Choose a boosting round on a Polars panel

Use `fit_polars_boosted_cv` when the best number of trees depends on how
accurately the model forecasts a full horizon. It trains one set of learners
per validation origin and adds one round to every learner before scoring.
The selected round applies to all leads in a fresh fit.

```sh
python -m pip install "falak-ml[columnar]" "lightgbm>=4.6,<5"
```

## Measure error on a final week

Reserve seven dates for an independent test. At each validation origin,
recursive forecasts feed their own predictions back into the lag features.

```python
import numpy as np
import polars as pl

from falak_ml.forecast import fit_polars_boosted_cv

days = np.arange(140)
sales = pl.DataFrame(
    {
        "ds": days,
        "y": 20 + days / 20 + 5 * np.cos(2 * np.pi * days / 7),
    }
)
result = fit_polars_boosted_cv(
    sales.head(133).lazy(),
    windows=3,
    horizon=7,
    freq=1,
    strategy="recursive",
    lags=[1, 7],
    rolling=[3],
    rounds=30,
    patience=4,
    learning_rate=0.2,
)
print(result.best_iteration)
print(result.history)
print(result.folds.filter(pl.col("iteration") == result.best_iteration))
forecast = result.predict().join(sales.tail(7), on="ds")
assert forecast.height == 7
print(forecast.select((pl.col("y") - pl.col("prediction")).abs().mean()))
```

For XGBoost, install `xgboost>=3,<4` and pass `engine="xgboost"`.
Use `strategy="direct", horizon=[1, 7]` for separate learners at two
specific leads, or `strategy="stacked", horizon=7` to share one learner
across leads. Supply future features to `result.predict(future)` if the
model uses known covariates. Use `result.fitted` for subsequent panel updates.
The incremental estimators do not support the portable Polars archive.

Set other training parameters by their name in the engine, for example
`params={"num_leaves": 63, "min_data_in_leaf": 20}`. They stay with the saved
model. [These defaults](boosting.md#set-the-parameters-of-the-engine) differ
from those of the engine. For the same trees as `LightGBMCV` of MLForecast,
start from `{"max_depth": -1, "min_data_in_leaf": 20, "learning_rate": 0.1}`.

## Read the selection evidence

- Windows end at the last training date and step back by the maximum lead
  unless you set `step`. A smaller step can score the same date at different
  leads. Those forecasts are correlated.
- Training uses the inputs released strictly before each origin. Scoring
  uses labels released strictly before the final refit origin. A delayed
  label can reduce the last window's `validation_rows`. Every window needs
  at least one released row with positive weight.
- Each window contributes equally. Within each window, `sample_weight`
  and `horizon_weight` multiply. Provide one horizon weight per lead
  through the maximum, including positions omitted by a sparse schedule.
  Sample weights also apply during training.
- The default criterion is mean absolute error after reversing target
  transforms. Choose `metric="smape"` for percentage errors. Use
  `direction=True` to minimize the wrong-direction rate first and break
  ties on value error, or `direction_penalty=2.0` to charge two extra
  units per wrong direction. A flat change has its own direction.
- The earliest best round wins. Training stops after `patience` rounds
  without improvement or at `rounds`. The selected
  `result.validation_predictions` are forecasts used for model selection.
  Use a separate holdout for a final assessment.

The lag design and forecast tables stay in Polars. Each learner receives
a numeric matrix, and only the scored vectors enter the shared pandas
metrics. Memory grows with the number of windows and direct learners.
See [pandas boosting](boosting-cv.md) for the related workflow.
