# Prepare distributed training rows once

Use `forecast.preprocess_distributed` to compare LightGBM and XGBoost on
the same examples. Falak validates the history, builds features and checks
releases once. A `PreparedDistributed` object keeps the results on the
Dask workers. Each call to `fit` trains fresh trees. You can also compare
[random forests](distributed-forests.md) on the same prepared rows.

## Compare a week of demand forecasts

Install both engines on the client and workers. From this checkout, run

```sh
python -m pip install "falak-ml[pooled]" 'xgboost-cpu>=3,<4'
```

Save the following script and run it from the repository root. It holds
out the last week, gives weekend observations twice the training weight
and measures unweighted mean absolute error in demand units. Prediction
runs after both workers have stopped.

```python
import dask.dataframe as dd
import pandas as pd
from distributed import Client
from lightgbm.dask import DaskLGBMRegressor
from xgboost.dask import DaskXGBRegressor

from falak_ml import forecast


def main():
    data = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
    origin = data.ds.max() - pd.Timedelta(6, "D")
    data["weight"] = 1 + data.ds.dt.day_of_week.ge(5)
    training = dd.from_pandas(data.loc[data.ds < origin], npartitions=4)
    with Client(n_workers=2, threads_per_worker=1) as client:
        recipe = forecast.distributed_model(
            client,
            estimator=DaskLGBMRegressor(
                n_estimators=8, min_child_samples=5, verbosity=-1
            ),
            partitions=2,
            log1p=True,
            differences=7,
            scale=True,
            mix_rows=True,
        )
        with forecast.preprocess_distributed(
            training, recipe, sample_weight="weight", as_of=origin, horizon=7
        ) as prepared:
            print(prepared.training_rows, prepared.feature_names)
            columns = ["unique_id", "ds", "actual", "target"]
            print(prepared.to_frame()[columns].head(3))
            candidate = DaskXGBRegressor(
                n_estimators=8, max_depth=3, tree_method="hist"
            )
            models = {
                "LightGBM": prepared.fit().to_local(),
                "XGBoost": prepared.fit(candidate).to_local(),
            }

    for name, model in models.items():
        scored = model.predict().merge(
            data, on=["unique_id", "ds"], validate="one_to_one"
        )
        assert len(scored) == 14
        print(name, (scored.prediction - scored.y).abs().mean())


if __name__ == "__main__":
    main()
```

## Inspect the examples

`to_frame()` returns a Dask DataFrame. Inspect a few rows or compute small
aggregates to keep the full matrix off the client. Only the columns listed
by `feature_names` enter the estimator. The other columns include series
and date keys, `actual` in original units, `target` after the configured
transforms and scaling, and `sample_weight` when supplied. The target
precedes any booster-specific centering. Predictions restore the original
units. A recursive fit has a single count in `training_rows`. With
[direct forecasts](distributed-direct.md) the tuple holds one count for
each fitted lead in increasing order.

The same API accepts pandas input. All histories must end together.
`as_of` checks the expected first forecast date. Slice the history before
preparing it. Delayed labels and covariates in `known` must satisfy the
same `available_at` and `known_at` checks as a [partitioned
fit](distributed-frame.md). Zero-weight rows can supply later lags but do
not appear among the fitted examples.

## Reuse and release the cache

Change the estimator or its settings with `prepared.fit(estimator)`.
Prepare a new cache when the data, cutoff or feature recipe changes. Use
[distributed cross-validation](distributed-frame-cv.md) for multiple
origins. Reusing a later cache for an earlier fold would leak information.

[Mixing rows](distributed-mix.md) can improve binning across series with
different ranges. It keeps an extra copy of the shuffled training matrix
in memory. The inspection frame retains its original series partitions.
LightGBM can still choose different bins when worker assignments change,
so small differences in the printed errors are possible.

Exit the context manager or call `prepared.close()` to release cache
references. A retained Dask frame can keep its own references alive.
The client stays open and the fitted models remain usable. See the
[XGBoost guide](distributed-xgboost.md) for saving checkpoints.
