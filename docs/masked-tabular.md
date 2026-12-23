# Forecast many leads with a single sampled training table

A retailer predicting the next 14 days knows yesterday's sales at the first
target date. For the second target date, its one-day sales lag would require
the first prediction day's actual sales. `masked_tabular` hides that lag,
includes the forecast lead explicitly and predicts all dates in one batch.

## Compare two ways to train a direct model

This example uses daily sales for two stores and a promotion schedule
published before the first observation. There are 90 observed days and
14 additional days of scheduled promotions per store.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from falak_ml.forecast import regression, run
from falak_ml.forecast.masked_tabular import masked_tabular

day = np.arange(104)
promotion = (day % 10 == 0).astype(int)
sales = pd.concat(
    [
        pd.DataFrame(
            {
                "unique_id": store,
                "ds": pd.date_range("2025-01-01", periods=len(day)),
                "y": np.where(
                    day < 90,
                    baseline + day % 7 + promotion * 10,
                    np.nan,
                ),
                "promotion": promotion,
                "known_at": pd.Timestamp("2024-12-01"),
            }
        )
        for store, baseline in [("north", 30), ("south", 45)]
    ],
    ignore_index=True,
)
forest = RandomForestRegressor(n_estimators=40, random_state=42)
lags = (1, 2, 7, 14, 28)
result = run(
    sales,
    {
        "sampled": masked_tabular(forest, lags=lags, seed=42),
        "stacked": regression(
            forest, lags=lags, strategy="stacked", scale=False
        ),
    },
    horizon=14,
    windows=2,
    known=("promotion",),
    level=None,
    ensemble=False,
    select=False,
)
print(result.leaderboard)
sampled = result.future.query("model == 'sampled'")
assert len(sampled) == 28
assert np.isfinite(sampled.prediction).all()
```

The two recipes use different features. Stacked regression generates rows
for multiple leads at each sufficiently long history. The sampled model
draws one lead per historical target after the first date of each series,
so the final fit above uses at most 178 rows. A fixed seed reproduces the
lead draws for the same panel and horizon. Set the estimator's own random
seed too. Compare held-out errors by lead before choosing a recipe, since
some leads can receive few or even zero training examples.

## Forecast series of different sizes

By default the model trains on the original units, so its error is mostly
that of the largest series. Divide each series by its mean absolute value
and train on absolute errors. LightGBM is quick and reads missing lags.
Install it with
`python -m pip install "falak-ml[forecast]" "lightgbm>=4.6,<5"`.

```python
import lightgbm
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(5)
days = pd.date_range("2025-01-01", periods=200)
parts = []
for index, size in enumerate(np.geomspace(10, 10_000, 20)):
    level = size * np.exp(0.03 * rng.normal(size=200).cumsum())
    weekend = 1 + 0.2 * (days.day_of_week >= 5)
    parts.append(
        pd.DataFrame(
            {"unique_id": f"store-{index}", "ds": days, "y": level * weekend}
        )
    )
sales = pd.concat(parts, ignore_index=True)
lags = (*range(1, 9), 14, 21, 28)


def trees(**options):
    return lightgbm.LGBMRegressor(learning_rate=0.05, verbose=-1, **options)


recipes = {
    "plain": forecast.masked_tabular(trees(), lags=lags),
    "scaled": forecast.transform(
        forecast.masked_tabular(trees(objective="l1"), lags=lags),
        scale="mean_abs",
    ),
}
rows = forecast.backtest(sales, recipes, horizon=14, windows=3)
error = (rows["prediction"] - rows["actual"]).abs() / rows["actual"]
print(error.groupby(rows["model"]).mean().round(3).to_string())
```

```text
model
plain     0.533
scaled    0.092
```

The scaled model misses the average store by 9%, the plain one by 53%.
For ranges, use the same trees in
[`quantile_regression`](tabular-quantiles.md) with `strategy="masked"`.
If a known input such as a price differs in level between series, also add
[a copy relative to its average](input-levels.md#add-a-copy-yourself).

## How time and feature availability work

For a target at position `t` with sampled lead `h`, the latest history
position is `t - h`. Target-relative lag `k` is available if `h <= k <= t`
using zero-based positions. Other lags are missing. The lead itself helps
distinguish dates when two masks are identical. For example, with lags 1,
7 and 14, both leads 2 and 3 hide only lag 1 in a long series.

The last value before the forecast starts, at position `t - h`, is known at
every lead, so it has its own column. With LightGBM on scaled series it cut
the [MASE](evaluation.md) by 20% for 60 daily, 16% for 60 weekly, 9% for 150
monthly and 4% for 150 quarterly M4 series. Hourly M4 and weekly grocery
series changed by less than 1%. Set `latest=False` to leave it out.

- The training sampler redraws any lead that would leave no history.
  Each ID needs at least two observations on a shared regular calendar.
- `run` checks publication times at the forecast origin. The model also
  checks each simulated training origin. It drops examples when a label in
  the required prefix or a scheduled feature was unpublished at that time.
  Release at the cutoff is too late. A delay of two periods adds two bridge
  predictions before lead 1 of the reported horizon.
- A `past` feature is held at the last observed position. Numeric `static`
  and one-hot `categorical` fields accompany every row. Scheduled `known`
  features and optional calendar features refer to the target date.
- Supply a cloneable regressor that supports missing features. The default
  is a seeded random forest. The model fits anew at each origin and uses
  the original target units. Scale series of different sizes as shown above.
  To fit separate models, pass the same recipe to `run_independent`.

The masking rule adapts
[AutoGluon's direct tabular sampler](https://github.com/autogluon/autogluon/blob/v1.6.4/timeseries/src/autogluon/timeseries/models/autogluon_tabular/mlforecast.py#L528-L539).
Falak adds short-history draws, explicit leads and publication checks.
