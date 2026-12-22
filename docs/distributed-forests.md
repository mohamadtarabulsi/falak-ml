# Compare distributed random forests

Train two forests on the same released examples and compare their
predictions after the workers stop. Both engines split the training
work across Dask processes. A local scikit-learn random forest cannot
serve as a distributed estimator.

## Hold out a week and reopen both models

From this checkout, install the Dask dependencies and XGBoost.

```sh
python -m pip install "falak-ml[pooled]" 'xgboost-cpu>=3,<4'
```

Run this script from the repository root. It trains on two series and
prints mean absolute error over the last 14 observations, in demand units.
The temporary checkpoints are removed when the script exits.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from distributed import Client
from lightgbm.dask import DaskLGBMRegressor
from xgboost.dask import DaskXGBRFRegressor

from falak_ml import forecast


def train(directory, history):
    candidates = {
        "lightgbm": DaskLGBMRegressor(
            boosting_type="rf",
            n_estimators=12,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=5,
            random_state=3,
            verbosity=-1,
        ),
        "xgboost": DaskXGBRFRegressor(
            n_estimators=12, max_depth=4, random_state=3
        ),
    }
    with Client(n_workers=2, threads_per_worker=1) as client:
        recipe = forecast.distributed_model(client, partitions=2, lags=[1, 7])
        with forecast.preprocess_distributed(
            history, recipe, horizon=7
        ) as prepared:
            for name, estimator in candidates.items():
                fitted = prepared.fit(estimator)
                fitted.save(directory / f"{name}.zip")


def main():
    data = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
    origin = data.ds.max() - pd.Timedelta(6, "D")
    with TemporaryDirectory() as temp:
        train(Path(temp), data[data.ds < origin])
        for path in sorted(Path(temp).glob("*.zip")):
            model = forecast.load_distributed(path)
            scored = model.predict().merge(
                data, on=["unique_id", "ds"], validate="one_to_one"
            )
            assert len(scored) == 14
            print(path.stem, (scored.prediction - scored.y).abs().mean())


if __name__ == "__main__":
    main()
```

## Sampling and later updates

- For LightGBM, use `boosting_type="rf"` and sample rows or columns.
  To sample rows, set `subsample` strictly between zero and one and
  `subsample_freq` to a positive integer. To sample features, set
  `colsample_bytree` strictly between zero and one.
- For XGBoost, `DaskXGBRFRegressor` builds `n_estimators` parallel trees
  in one round. Its defaults include `learning_rate=1`, `subsample=0.8`,
  `colsample_bynode=0.8` and `reg_lambda=0.00001`. Set
  `colsample_bynode` above zero and at most one, and `reg_lambda` to a
  finite nonnegative number. The remaining [CPU histogram limits](distributed-xgboost.md)
  also apply. XGBoost 3.5 deprecates this estimator, so prefer LightGBM for
  new forests.

Both engines support [direct leads](distributed-direct.md), training
weights and [reusing features](distributed-preprocessing.md). To adapt a
checkpoint to a new batch, call `refresh` with a new recipe from the same
engine. The added forest predicts the original model's residuals. Each
LightGBM forest keeps its own averaging factor, even if the new forest
has a different tree count. To train one forest on all observations,
repeat the fit with the combined history.
