# Track and reload forecasts with MLflow

Run `python -m pip install "falak-ml[mlflow]"`. The example uses SQLite in the
current directory. Run it somewhere private, since the saved model contains
series IDs, recent observations and fitted state.

```python
from pathlib import Path

import mlflow
import pandas as pd

from falak_ml import forecast

database = Path("runs.sqlite").resolve()
mlflow.set_tracking_uri(f"sqlite:///{database}")
history = pd.DataFrame(
    {"ds": pd.date_range("2025-01-01", periods=60), "y": range(60)}
)
fitted = forecast.fit_regression(history, horizon=7)
info = forecast.log_mlflow(fitted, name="daily-sales")
print(info.model_uri)

restored = forecast.load_mlflow(info.model_uri)
print(restored.predict())
```

`log_mlflow` uses the active run or opens and closes a run for you. To link
scores from your backtest to the run and model, pass a mapping such as
`metrics={"validation_mae": mae}` with finite values. The model records the
forecast origin, estimator count and training row counts. Persistence supports
the same linear regressions and preprocessing as `save_regression`.

## Predict through MLflow

Use [MLflow's pyfunc interface](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.pyfunc.html)
only with models from trusted sources. Loading a pyfunc model can execute
the loader named in its metadata. Falak supplies the loader in the installed
package and writes the regression as one data file.

```python
model = mlflow.pyfunc.load_model(info.model_uri)
future = fitted.make_future_dataframe()
pd.testing.assert_frame_equal(model.predict(future), fitted.predict())
```

Each request takes one pandas DataFrame covering **all** fitted IDs and
forecast dates. Include any known covariates and their `known_at` timestamps
strictly before the origin. Omit `y`. Each call starts with the same lag state.
For updates, subsets or different horizons, use the native restored model.

`load_mlflow` accepts the `models:/m-...` URI returned by `log_mlflow`. It
downloads just `data/model.falak` from the configured tracking store and
validates the archive without importing model code or unpickling objects.
Use a trusted tracking server and artifact store. Keep the same Falak version
installed in training and prediction environments.
