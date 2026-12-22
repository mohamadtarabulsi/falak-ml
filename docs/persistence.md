# Save a fitted regression and resume forecasting

A daily forecast job can load yesterday's model, add newly published sales,
and forecast the next week without training again. Run this example from the
repository root after installing `python -m pip install "falak-ml[forecast]"`.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from falak_ml import forecast
from falak_ml.forecast.persistence import load_regression, save_regression

sales = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
last_day = sales["ds"].max()
history = sales.loc[sales["ds"] < last_day]
latest = sales.loc[sales["ds"] == last_day]
recipe = forecast.lag_regression(rolling=[7], expanding=True, ewm=0.3)
model = forecast.fit_regression(history, recipe, horizon=7)

with TemporaryDirectory() as directory:
    path = Path(directory) / "sales.falak"
    save_regression(model, path)
    restored = load_regression(path)
    pd.testing.assert_frame_equal(restored.predict(), model.predict())

    restored.update(latest)
    print(restored.predict().head())
    save_regression(restored, path)
```

For a scheduled job, use a persistent path in an existing directory.
Saving writes a temporary file and replaces the destination once complete.
Each load creates an independent copy. Updates advance lag statistics and
the forecast origin while keeping the fitted parameters fixed. Supply
future covariates to `predict(future=...)` just as you would after training.

## Save any model

`save` accepts every fitted model, including estimators, pipelines and
functions from your own code. Reload a file with custom Python objects by
passing `trusted=True`.

```python
import numpy as np
from sklearn import base


class Median(base.RegressorMixin, base.BaseEstimator):
    """Predicts the median of the training targets."""

    def fit(self, design, target):
        self.level_ = float(np.median(target))
        return self

    def predict(self, design):
        return np.full(len(design), self.level_)


predictor = forecast.Predictor(horizon=7).fit(
    history, {"median": forecast.regression(Median()), "ridge": recipe}
)
with TemporaryDirectory() as directory:
    path = Path(directory) / "sales.falak"
    predictor.save(path)
    restored = forecast.Predictor.load(path, trusted=True)
pd.testing.assert_frame_equal(restored.predict(), predictor.predict())
```

Falak writes one of two formats and picks it for you.

| Format | Used for | Opening the file |
| --- | --- | --- |
| Numbers and settings | The [learners below](#models-stored-as-numbers), and other models that Falak can rebuild | Never runs code from the file |
| Python objects | Everything else | Can run any code its author put inside, so it needs `trusted=True` |

Only trust files from people and storage you would accept code from. To
make sure a file can be shared safely, call `save(path, data_only=True)`.
It raises an error instead of storing Python objects.

A model above the [size limits](#contents-of-a-data-only-file) is also stored
with Python objects, and `save` warns about it. A predictor may use up to
1 GiB. [compact_predictor](predictor-compact.md) makes one smaller by leaving
out models without a vote.

Classes and functions from a script or notebook are stored inside the file.
Those from an installed package or module are imported again, so install the
same packages before loading. Keep the same version of Falak, Python and the
model's library. Retrain after upgrading them.

The same options work on every `save` and `load` in `falak_ml.forecast`,
and on `save_regression` and `save_polars`. For other results, such as a
dictionary of recipes and scores, use `forecast.save_object(value, path)` and
`forecast.load_object(path, trusted=True)`.

### Open faster in a daily job

A job that only opens files it wrote itself can store any predictor with
`save_object`. The file holds the fitted model as it is, with its native
LightGBM, XGBoost or scikit-learn objects.

```python
with TemporaryDirectory() as directory:
    path = Path(directory) / "job.falak"
    forecast.save_object(predictor, path)
    job = forecast.load_object(path, trusted=True)
    job.update(latest)
    print(job.predict().head())
    forecast.save_object(job, path)
```

We timed a LightGBM predictor with 300 days of 2,000 series. `load_object` took
0.07 s and `Predictor.load` 0.5 s. Saving took 0.1 to 0.2 s with both, for files
of 20 MB and 9 MB, and both gave the same forecasts.

## Open only the file you saved

A file can be replaced by mistake or on purpose. Note its SHA-256 fingerprint
when you save it, and keep the fingerprint somewhere else, such as your
settings or a password store. Every `load` that opens one file in
`falak_ml.forecast`, and `TablePredictor.load`, takes it as `sha256=`:

```python
history = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=60),
    "y": [float(day % 7) for day in range(60)],
})
predictor = forecast.Predictor(horizon=7).fit(
    history, {"last week": forecast.seasonal(7)}
)
with TemporaryDirectory() as directory:
    path = Path(directory) / "sales.falak"
    predictor.save(path)
    fingerprint = forecast.file_sha256(path)
    forecast.Predictor.load(path, sha256=fingerprint)

    path.write_bytes(path.read_bytes() + b"changed")
    try:
        forecast.Predictor.load(path, sha256=fingerprint)
    except ValueError as error:
        print(str(error).split(". ")[0])
```

```text
sales.falak is not the file you expected, so it was not opened
```

The check runs on a private copy, and that copy is what opens. Nobody can swap
the file in between. The fingerprint says that the file is the one you saved.
It doesn't make a stranger's file safe.

## Models stored as numbers

Use [regression](regression.md) or [lag_regression](pooled-lags.md) with
any of the following learners. A two-step pipeline can include a leading
`StandardScaler` for linear, nearest-neighbor and support vector models.

| Learner | Supported options |
| --- | --- |
| Linear | Ridge, LinearRegression, Lasso, ElasticNet and HuberRegressor |
| KNeighborsRegressor | Uniform or distance weights with Euclidean, Manhattan, Minkowski or Chebyshev distance |
| SVR | Linear, polynomial, radial basis and sigmoid kernels |
| Forests | RandomForestRegressor and ExtraTreesRegressor |
| Boosted trees | The `boosting` and `hist_boosting` recipes, supported LightGBM, XGBoost and CatBoost recipes from `tabular_models` or `search_preset`, and [LGBMRegressor](#save-your-own-lightgbm-model) with numerical splits and constant leaves |

Recipes from `tabular_models` and `search_preset` allow up to 256 trees with explicit depths from 1 to 8.
The histogram recipe also accepts `max_depth=None`. Its fixed 31-leaf limit
bounds depth at 30. Set `early_stopping` to `True`, `False` or `"auto"`.
Custom callables, precomputed kernels and other pipelines use the
[Python object format](#save-any-model).

A reopened tree model predicts from the stored numbers, without the library
that trained it, and about as fast. With 100 LightGBM trees, 14 days for 2,000
series take 0.06 s after reopening and 0.04 s before.

An SVR agrees to about 1e-12 after reopening, because Falak then computes its
kernel with NumPy. [`save_object`](#open-faster-in-a-daily-job) keeps every bit.

### Save your own LightGBM model

An `LGBMRegressor` you configure yourself works with `save_regression` and
[`Predictor.save`](predictor.md#save-and-advance). Reloading gives the same
predictions, and a predictor can refit it with the original options.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm
import numpy as np
import pandas as pd

from falak_ml import forecast

days = np.arange(120)
sales = pd.DataFrame(
    {"ds": pd.date_range("2025-01-01", periods=120), "y": days + days % 7}
)
learner = lightgbm.LGBMRegressor(
    objective="mae", n_estimators=300, min_child_samples=5, verbose=-1
)
predictor = forecast.Predictor(horizon=7).fit(
    sales, models={"lightgbm": forecast.regression(learner)}
)
with TemporaryDirectory() as directory:
    path = Path(directory) / "sales.fv"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
pd.testing.assert_frame_equal(restored.predict(), predictor.predict())
```

The objective can be squared error, `mae`, `huber`, `fair`, `quantile` or
`mape`. Poisson, gamma and Tweedie models, custom objectives, linear leaves
and options that name files use the [Python object format](#save-any-model).
Loading a predictor with this model needs LightGBM installed.

The file preserves recursive, direct and stacked strategies, selected leads,
categorical levels, target scaling and built-in lag transforms. You can
[subset or transfer](transfer.md) a restored model. To change coefficients,
call `fit_regression` again with the training data.

## Reload an ensemble

A [Predictor](predictor.md) stores each member's training options alongside
its fitted state. Use `history` and `latest` from the first example on this
page to save the ensemble, restore it, then refit using the latest
observations.

```python
models = {
    "nearest": forecast.model(
        "knn", estimator_kwargs={"weights": "distance", "n_neighbors": 3}
    ),
    "robust": forecast.model("huber"),
    "nonlinear": forecast.model("svr"),
}
predictor = forecast.Predictor(2).fit(history, models, windows=2)
with TemporaryDirectory() as directory:
    path = Path(directory) / "ensemble"
    predictor.save(path)
    loaded = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(loaded.predict(), predictor.predict())
    loaded.update(latest, refit=True)
    print(loaded.predict())
```

## Contents of a data-only file

Version 1 stores linear predictors as a JSON manifest and little-endian
64-bit numeric arrays. Version 2 extends the format for tree ensembles,
storing feature indices, thresholds, child offsets and leaf values.
Version 3 adds boosted training recipes. Version 4 stores Huber coefficients,
support vectors and dual coefficients, or the full fitted nearest-neighbor
design and its responses. The loader rebuilds the neighbor search index
from these rows. Archives for direct KNN models can grow rapidly because each
lead keeps a separate training table.

Averaged forests take about a third of the space of 64-bit arrays. They compare
inputs in 32 bits, so the file keeps each threshold as the 32-bit number that
splits the inputs in the same way. Leaf values keep 64 bits. The optional field
`splits` marks these files. Forecasts are identical, and files from earlier
releases still open. An earlier release cannot open a file with this field.

The loader checks the version, expected fields, dimensions, values and a
SHA-256 checksum. It uses only validated numerical data for prediction
without deserializing Python objects or calling LightGBM. The limits are
16 MiB of metadata, 512 MiB of array data and a maximum lead of 1,000,000
periods.

The file contains series IDs, recent observations, feature values and
model weights in plain form. Protect it like the source data. A checksum
can detect accidental corruption. It cannot verify who produced the file.
