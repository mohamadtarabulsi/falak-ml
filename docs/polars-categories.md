# Forecast with categorical columns in Polars

Use `fit_categorical_polars` when a store, product or promotion has a discrete
label. Declare each field's role and include its name in `categorical`. The
regressor sees numeric indicator columns. A price or other continuous feature
can share the same role without appearing in `categorical`.

This example assumes the promotion schedule is published before the first
observation. The third lead ignores that schedule. Weather codes enter only
through historical observations.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from falak_ml import forecast

sales = pl.DataFrame({
    "unique_id": ["a"] * 60,
    "ds": range(60),
    "y": [10 + i / 5 + 4 * (i % 2) - i % 3 for i in range(60)],
    "promo": ["regular", "sale"] * 30,
    "known_at": [-1] * 60,
    "weather": [i % 3 for i in range(60)],
    "district": ["east"] * 60,
})
options = dict(
    freq=1,
    horizon=(1, 3),
    lags=(1, 2),
    known=("promo",),
    known_by_horizon={3: ()},
    past=("weather",),
    static=("district",),
    categorical=("promo", "weather", "district"),
)

folds = forecast.categorical_polars_cv(sales, windows=3, **options)
assert folds.height == 6

model = forecast.fit_categorical_polars(sales.lazy(), **options)
assert model.categories["promo"] == ("regular", "sale")
future = model.make_future_dataframe().with_columns(
    promo=pl.lit("clearance"), known_at=pl.lit(58)
)
predictions = model.predict(future)
print(predictions.select("unique_id", "ds", "prediction"))

with TemporaryDirectory() as directory:
    path = Path(directory) / "retail.falak"
    model.save(path)
    restored = forecast.CategoricalPolars.load(path)
    assert restored.predict(future).equals(predictions)
```

Labels can be strings, integer codes, true and false, Polars categoricals or
enums. Codes are compared as strings. A missing label raises an error that
names the first series and date, because a gap could mean that no promotion
ran or that nobody recorded it. Fill it with a label of your own, such as
`none`. Rows of the plan need no past labels, and leads that ignore the plan
need no planned labels. Each field gets one indicator per observed label
and a separate indicator for unseen labels such as `clearance`. The model
has no fitted effect for that new promotion until a refit. Unseen static
labels on transfer raise an error. Static values must stay constant within
each series. The default limit of 64 observed labels per field guards against
large dense designs. Set `max_categories` deliberately for larger vocabularies.

## Compare models and deploy a blend

Pass the same `categorical` fields to `polars_run` to rank several models
on the same historical dates, then combine them. The promotion schedule
covers the forecast dates, so append it with empty targets.

```python
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

plan = pl.DataFrame({
    "unique_id": ["a"] * 3,
    "ds": [60, 61, 62],
    "promo": ["sale", "regular", "clearance"],
    "known_at": [58] * 3,
})
run = forecast.polars_run(
    pl.concat([sales, plan], how="diagonal"),
    {
        "ridge": Ridge(),
        "trees": ExtraTreesRegressor(n_estimators=20, random_state=7),
    },
    windows=12,
    step=1,
    direction_penalty=2,
    **options,
)
result = run.blend(levels=[0.5, 0.8])
print(result.leaderboard.select("model", "n", "mae", "miss_rate", "loss"))
print(result.future.select("ds", "level", "lower", "prediction", "upper"))

deployed = result.deploy()
with TemporaryDirectory() as directory:
    path = Path(directory) / "promotions.falak"
    deployed.save(path)
    reloaded = forecast.PolarsRun.load_blend(path)
assert reloaded.categories == run.fitted.categories
assert reloaded.predict().equals(result.future)
assert reloaded.predict(future, level=0.8).height == 2
```

For series of different size, pass `scale=True`. The models then learn the
effect of a label relative to how much each series usually varies. For daily
sales, averages of recent weeks such as `rolling=(7, 28)` often help too.

Every model sees the vocabulary learned at that fold's refit. Scores and
weights at each date use only results released before it. The deployed
blend keeps the labels from the final fit and accepts the original
columns in `predict`, `update`, `recalibrate` and `transfer`. See
[blending](polars-blend.md) for weight groups and interval refreshes.
`run.fitted` is a `CategoricalPolars` holding all of the compared models.
See the [algorithm](algorithms.md#which-labels-can-a-historical-forecast-use)
for how each fold learns its labels.

To also search lags and hyperparameters, pass `categorical` to
[`tune_polars`](polars-tuning.md#tune-with-store-product-or-promotion-labels)
or `auto_polars`.

## Which rows determine the vocabulary?

At each refit the vocabulary uses only released training rows within
`max_history`, when set. A scheduled feature also needs `known_at` strictly
before the row's timestamp. The usual Polars checks on availability at each
forecast origin still apply. Keep real publication times in `available_at`
and `known_at`. Future labels do not expand earlier folds' design matrices.
With `refit=False` the first fold's vocabulary stays fixed.

Use `update`, `transfer`, `subset` and `replace_history` with the original
column names. These operations preserve the fitted encoding. Supply only
the required future columns to `predict`. Use `fitted_values()` for in-sample
diagnostics and `categorical_polars_cv` for out-of-time comparisons.
Archives retain plaintext labels and history, so use trusted storage and
an estimator supported by the Polars archive format.

## Calibrate intervals for a numeric target

With categorical features such as promotion type, a new label can first
appear during a backtest. Learn a fresh vocabulary at each refit and use
errors from eight disjoint forecast windows to estimate both tails.
Signed errors can shift both limits to one side of the prediction when
the model systematically misses in the same direction. Use
`asymmetric=False` to center the interval on the prediction.

```python
calibrated = forecast.CategoricalPolars.calibrate(
    sales, windows=8, level=0.6, asymmetric=True, **options
)
bands = calibrated.predict(future, levels=(0.5, 0.6))
assert bands["n_calibration"].to_list() == [8] * 4
print(bands.select("ds", "level", "lower", "prediction", "upper"))

with TemporaryDirectory() as directory:
    path = Path(directory) / "intervals.falak"
    calibrated.save(path)
    loaded = forecast.CategoricalPolars.load_calibrated(path)
    assert loaded.predict(future, levels=(0.5, 0.6)).equals(bands)
```

By default the deployed model and vocabulary use a final fit on the full
history. Set `refit=False` to keep the first window's model and labels.
Inspect `calibrated.errors` for the observations behind the bounds.
Calling `update` advances history in place and keeps those errors fixed.
Use `recalibrate` on later observations or `transfer` to new series for
a new predictor with fresh errors. Both need the original plan columns
and publication times. See [interval calibration](polars-calibration.md)
for window sizing and tail support.
