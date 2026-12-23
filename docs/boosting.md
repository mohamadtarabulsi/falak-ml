# Choose the tree count on later dates

Use `fit_boosted_regression` to train a panel model with LightGBM, XGBoost or
CatBoost. Falak builds the same lag features as
[global regression](global.md), reserves a chronological validation window
and stops adding trees when its weighted mean absolute error stops improving.

Install the forecasting package and one engine. This example uses LightGBM.

```sh
python -m pip install "falak-ml[forecast]" "lightgbm>=4.6,<5"
```

For `engine="xgboost"`, install `xgboost>=3,<4`. For `engine="catboost"`,
install `catboost>=1.2.8,<2`. Falak imports only the requested engine.

Large tables train on every processor. `device="cuda"` or `devices="all"` trains
[on GPUs](speed-and-memory.md#use-one-gpu-or-several).

## Forecast three days of demand

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import fit_boosted_regression, regression

days = pd.date_range("2025-01-01", periods=120)
sales = pd.concat(
    [
        pd.DataFrame(
            {
                "unique_id": store,
                "ds": days,
                "y": base + 6 * (days.day_of_week >= 5) + np.arange(120) % 3,
                "available_at": days + pd.Timedelta(18, "h"),
                "region": region,
                "importance": weight,
            }
        )
        for store, region, base, weight in [
            ("a", "coast", 20, 1),
            ("b", "inland", 40, 2),
            ("c", "inland", 25, 1),
        ]
    ],
    ignore_index=True,
)
model = regression(scale=False, strategy="direct", lags=(1, 7))
result = fit_boosted_regression(
    sales,
    engine="lightgbm",
    model=model,
    horizon=3,
    validation_size=28,
    categorical=["region"],
    sample_weight="importance",
    rounds=100,
    patience=8,
)
print(result.validation)
print(result.predict())
```

Each direct lead gets its own trees and stopping decision. Set
`strategy="stacked"` to share trees and a stopping decision across leads.
Without `issue_at`, the default recursive model uses one-step validation, even if you request
multiple forecast steps. Pass a regression specification with `scale=False`
so target statistics cannot cross the split. The engine supplies the
estimator. Its settings include `depth`, `learning_rate` and `seed`. For
other settings see [engine parameters](#set-the-parameters-of-the-engine).

## Check what influenced the fit

- The first of the final 28 dates is the cutoff. Every training target must
  predate it and have an `available_at` strictly before it. Each validation
  forecast starts at or after the cutoff. At lead three this leaves 26
  possible validation origins per store, since the outcome must be observed.
- Each origin sees only released history. An unreleased lag or a required
  `known` feature with `known_at` at or after its origin removes that example.
  Use `known_by_horizon` to select available features per direct or stacked
  lead. Supply their future values and timestamps to `result.predict(future=...)`.
- Static `categorical` columns go to the engine as native categories. Each
  level needs a positive-weight training example in each fit. Zero-weight
  dates stay in lag histories and contribute to neither fitting nor scoring.
  An empty split for any lead raises an error.
- `result.validation_predictions` contains the rolling predictions, actual
  values and optional weights. `result.validation` reports weighted MAE and
  the selected tree count by lead. The selected trees stay fixed. The lag
  context advances through the last observation for future predictions.
  Keep a separate test period to estimate performance after model selection.
- Without `issue_at`, series can begin on different dates and must end
  together. All historical releases must precede the next forecast date.
  In this mode `result.fitted` supports subsetting IDs and updating history.
  The portable regression archive does not support these third-party boosters.

## Set the parameters of the engine

Pass any other training parameter in `params`, by the name that LightGBM,
XGBoost or CatBoost gives it. This fit needs at least 20 past rows in every
leaf and penalizes large leaf values.

```python
tuned = fit_boosted_regression(
    sales,
    model=model,
    horizon=3,
    validation_size=28,
    params={"num_leaves": 15, "min_data_in_leaf": 20, "lambda_l2": 1.0},
)
print(tuned.validation[["horizon", "best_iteration", "validation_mae"]])
```

```text
   horizon  best_iteration  validation_mae
0        1             148        0.114072
1        2             200        0.069749
2        3             200        0.055412
```

Falak starts from the defaults of the engine and changes these. A value in
`params` replaces them.

| Engine | What Falak sets |
|---|---|
| LightGBM | `max_depth` and `learning_rate` from the arguments, `min_data_in_leaf` 2, `num_leaves` 31 or fewer if the depth allows fewer, `force_col_wise` and `deterministic` true |
| XGBoost | `max_depth` and `learning_rate` from the arguments, `tree_method` "hist" |
| CatBoost | `depth` and `learning_rate` from the arguments |

- A leaf of two rows suits a few short series. With many noisy series, try
  the 20 rows that LightGBM uses by default. On 40 weekly grocery items this
  lowered the error by 12% (800 forecasts). On three monthly series it more
  than doubled the error (180 forecasts). Compare both on later dates.
- Use the arguments `rounds`, `patience` and `seed` for the number of trees,
  the stopping rule and the random seed. Falak also sets the objective, the
  metric, the number of threads and the categorical columns, and `device`
  chooses a GPU. These names raise an error in `params`.
- The same `params` work in [rolling validation](boosting-cv.md) and on
  [Polars panels](polars-boosting.md).

## Train on every row

Reserving the last dates costs training rows, and those are the newest ones.
If you know how many trees to use, for example from
[rolling validation](boosting-cv.md), set `validation_size=0`. Every released
row then trains `rounds` trees, and `patience` has no effect.

```python
full = fit_boosted_regression(
    sales,
    model=model,
    horizon=3,
    validation_size=0,
    rounds=100,
    categorical=["region"],
)
print(full.predict()[["unique_id", "ds", "prediction"]].head(3))
```

```text
  unique_id         ds  prediction
0         a 2025-05-01   20.065370
1         a 2025-05-02   21.059540
2         a 2025-05-03   28.018135
```

With 50 trees on 40 weekly grocery items and a product category, this lowered
the error by 5% (800 forecasts). There is no validation table to read, so
measure the accuracy on later dates. This needs series that end together. Leave
`issue_at` out.

## Issue forecasts when stores report at different times

Store `b` now publishes sales two days after the observation. Set `issue_at`
to the first forecast timestamp, even if the input file contains later rows.

```python
delayed = sales.copy()
late = delayed["unique_id"] == "b"
delayed.loc[late, "available_at"] = delayed.loc[late, "ds"] + pd.Timedelta(2, "D")
issued = fit_boosted_regression(
    delayed,
    issue_at=days[-1] + pd.Timedelta(1, "D"),
    horizon=3,
    model=model,
    validation_size=28,
    categorical=["region"],
    sample_weight="importance",
    rounds=100,
    patience=8,
)
print(issued.validation[["bridge", "horizon", "cutoff", "validation_rows"]])
print(issued.predict())
```

Only the continuous prefix released strictly before the issue date enters
each store's history. A missing release blocks all later observations from
that store. Each series needs enough released history to build its lags.
The first report period for store `b` is two steps past its next unobserved
date, so `bridge=2`. A horizon of one for this store uses a three-step
forecast from its latest released sale.

Each distinct bridge gets a separate fit. Its training and early stopping
examples pool eligible windows from **all** stores at that delay. The last
28 calendar periods through the latest released observation in the panel
define the shared validation window. A particular store may have fewer
validation rows or none. Filter `issued.validation_predictions` by `bridge`
before comparing errors.

This mode uses direct models by default and also accepts stacked models.
Supply future covariates only for the requested forecast dates, starting
at `issue_at`. Refit on the next issue date to refresh the delay groups.

## Forecast with changing categories

A scheduled campaign is known before a store opens. Its operating state is
observed at closing time and published with that day's sales. The region
stays fixed. To include all three, extend the example above.

```python
def campaign(dates):
    return np.where(dates.dt.day_of_week >= 5, "weekend", "regular")


stores = sales.assign(
    campaign=campaign(sales["ds"]),
    state=np.where(sales["y"] >= 30, "busy", "quiet"),
    known_at=days[0] - pd.Timedelta(1, "D"),
)
fit = fit_boosted_regression(
    stores,
    model=model,
    horizon=2,
    validation_size=20,
    categorical_known=["campaign"],
    categorical_past=["state"],
    categorical=["region"],
)
future = pd.MultiIndex.from_product(
    [stores["unique_id"].unique(), pd.date_range(days[-1], periods=3)[1:]],
    names=["unique_id", "ds"],
).to_frame(index=False)
future["campaign"] = campaign(future["ds"])
future["known_at"] = days[-1]
print(fit.predict(future=future))
```

- `categorical_known` uses the label on the forecast date. Its `known_at`
  must precede the issue time. Select labels by lead with
  `known_by_horizon`, just as for numeric scheduled features.
- `categorical_past` uses the most recent historical row in the lag window.
  It inherits the target's release time. Publish it alongside the target or
  set `available_at` to the later release. Use direct or stacked forecasting
  for multiple steps with observed features.
- Give each feature a single role. Use strings or integers consistently
  within each categorical column. The engine treats these as labels even
  when represented by integers. A label used in validation or prediction
  must occur in a released, positive-weight training example for that
  learner. A level seen only at another lead or in a later fold can
  therefore raise an error. An excluded lead does not require the level.

[Rolling validation](boosting-cv.md) accepts the same category roles and
rebuilds its native category codes separately for each training window.
