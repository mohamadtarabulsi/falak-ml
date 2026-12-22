# Predict selected dates with Dask

A store ordering tomorrow's stock and planning next week's delivery may
want only days 1 and 7. Set `strategy="direct"` on `distributed_model` and
pass `horizon=(1, 7)` to train one booster for each of those leads. Both
use the observed history. The day 7 model learns against day 7 labels,
without feeding predictions for days 1 through 6 back into its lags.

Use `horizon=7` for seven daily models. The default strategy remains
`"recursive"`, which trains one booster and reuses it for each step.

## Hold out a week and predict offline

Install `python -m pip install '.[pooled]'` from this checkout. Save the
script below and run it from the repository root. It inspects eligible
training counts, fits two LightGBM models on two workers and loads them
after the cluster stops. For [XGBoost](distributed-xgboost.md), use a
`DaskXGBRegressor` with a supported objective as the estimator. Both engines
also support [random forests](distributed-forests.md).

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import dask.dataframe as dd
import pandas as pd
from distributed import Client
from lightgbm.dask import DaskLGBMRegressor

from falak_ml import forecast


def main(directory):
    data = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
    origin = data.ds.max() - pd.Timedelta(days=6)
    history = dd.from_pandas(data[data.ds < origin], npartitions=2)
    archive = Path(directory) / "orders.zip"
    with Client(n_workers=2, threads_per_worker=1) as client:
        recipe = forecast.distributed_model(
            client,
            strategy="direct",
            estimator=DaskLGBMRegressor(
                n_estimators=8, min_child_samples=5, verbosity=-1
            ),
            partitions=2,
            scale=True,
        )
        with forecast.preprocess_distributed(
            history, recipe, as_of=origin, horizon=(1, 7)
        ) as prepared:
            print("Rows for days 1 and 7", prepared.training_rows)
            fitted = prepared.fit()
            fitted.save(archive)

        arrivals = dd.from_pandas(data[data.ds >= origin], npartitions=2)
        original = forecast.load_distributed(archive)
        updated = original.refresh_dask(arrivals, recipe)
        assert updated.training_rows == (14, 2)
        updated.save(Path(directory) / "restocked.zip")

    offline = forecast.load_distributed(archive)
    predictions = offline.predict()
    assert list(predictions.horizon) == [1, 7, 1, 7]
    scored = predictions.merge(data, on=["unique_id", "ds"], validate="1:1")
    assert len(scored) == len(predictions)
    scored["error"] = (scored.prediction - scored.y).abs()
    print(scored.groupby("horizon").error.mean())

    restocked = forecast.load_distributed(Path(directory) / "restocked.zip")
    assert restocked.origin > offline.origin
    assert list(restocked.predict().horizon) == [1, 7, 1, 7]


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        main(folder)
```

## How the lead selection works

- [Preprocessing](distributed-preprocessing.md), `fit_distributed` and
  `fit_distributed_frame` accept positive, strictly increasing direct leads.
  Each training row uses the target date's weight. Known inputs must be
  available at its simulated forecast origin. Zero weights are excluded.
  Every fitted lead needs eligible examples. The prepared object keeps
  one matrix per fitted lead, so memory grows with the number of models.
- Use `make_future_dataframe()` or `make_future_dask()` for the dates
  required by known inputs. A positive integer passed to `predict` limits
  the last lead and cannot extend the fitted horizon. With
  [differencing](distributed-transforms.md), intermediate models and inputs
  are needed to reconstruct levels, even for sparse forecasts. Their rows
  count toward `training_rows`. Only requested leads are returned.
- [Cross-validation](distributed-cv.md) and
  [partitioned cross-validation](distributed-frame-cv.md) accept the same
  lead selection. They evaluate the complete path through the last lead,
  including any publication delay, and return the selected scoring dates.
  The last lead sets the default stride. If the delay can grow between
  origins, use `refit=True` so each fit covers the required path.
- `update` and `update_dask` advance observed lags with the trees fixed.
  With either engine, [refresh](distributed-fit.md#what-a-refresh-learns) or
  `refresh_dask` adds a correction for each fitted lead. In the example,
  a week of new data per store supplies seven day 1 errors but only one
  day 7 error. Wait for enough observations to cover the longest lead
  and for every lead to have an eligible row with positive weight.
- To train another block on complete histories, use `resume`.
  Both approaches keep the saved lead selection and leave the original
  model intact. [XGBoost](distributed-xgboost.md) allows up to 256 trees
  per lead across all rounds.
