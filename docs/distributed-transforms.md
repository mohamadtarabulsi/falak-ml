# Train on differences and forecast original values

For daily sales with a weekly pattern, try `differences=7` to predict
the change from the same day a week earlier. Use `differences=(1, 7)`
to subtract yesterday's value first, then subtract the change a week
ago. Each ID loses eight observations before the first lag feature can
be built. Start with an untransformed baseline and compare both on the
same future dates in sales units.

The optional steps run in this order on each worker.

1. `log1p=True` maps each observed value to `log(1 + y)`. All observations
   must exceed −1.
2. `differences` applies each positive fixed lag in the supplied order.
   Automatic lag selection is unavailable for distributed training.
3. `scale=True` standardizes the remaining targets per ID with the
   training mean and population standard deviation. Constant series use
   a divisor of one.

The defaults skip all three steps. Known features and sample weights
stay on their original dates. Each prediction reverses the steps in
order from scaling back to the original units. Inverting `log1p` uses
`expm1` directly, without correcting for mean bias or clipping values
to zero.

## Compare, refresh and serve offline

Install `falak-ml[pooled]`. Save the block as a Python file and run it from
the repository root. It holds out the last week for a worker-side
refresh, saves a checkpoint and checks the forecasts after the cluster
has stopped.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import dask.dataframe as dd
from distributed import Client
from lightgbm.dask import DaskLGBMRegressor
import pandas as pd

from falak_ml import forecast


def main():
    data = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
    recent = data.ds > data.ds.max() - pd.Timedelta(7, "D")
    history, arrivals = data.loc[~recent], data.loc[recent]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "sales.fv"
        with Client(n_workers=2, threads_per_worker=1) as client:

            def candidate(**options):
                return forecast.distributed_model(
                    client,
                    estimator=DaskLGBMRegressor(
                        n_estimators=5, min_child_samples=5, verbosity=-1
                    ),
                    partitions=2,
                    **options,
                )

            models = {
                "levels": candidate(),
                "weekly": candidate(log1p=True, differences=(1, 7), scale=True),
            }
            folds = forecast.distributed_backtest(
                history, models, horizon=7, windows=2
            )
            error = (folds.actual - folds.prediction).abs()
            print(error.groupby(folds.model).mean())
            config = models["weekly"]
            fitted = forecast.fit_distributed_frame(
                dd.from_pandas(history, npartitions=4), config, horizon=7
            )
            refreshed = fitted.refresh_dask(
                dd.from_pandas(arrivals, npartitions=2), config
            )
            refreshed.save(path)
            expected = refreshed.predict()

        offline = forecast.load_distributed(path).to_local()
        result = offline.predict()
        pd.testing.assert_frame_equal(result, expected)
        print(result[["unique_id", "ds", "reference", "prediction"]])


if __name__ == "__main__":
    main()
```

## What is available at each step

- Each training input requires the prior target history to be released
  before that example's forecast origin. This still applies when a
  delayed observation is among the leading rows trimmed by differencing.
  Cross-validation restores the complete path through any release gap
  before retaining the requested leads.
- Forecasts, references, validation errors and `after_predict` callbacks
  use original units. An edited prediction feeds the next step through
  the same transforms. A `before_predict` callback sees lag features
  in the model's training units.
- The checkpoint keeps the latest original observation and the values
  required for each inverse difference. A refresh uses the saved state
  and learns from residuals for each lead on the model's training scale.
  A batch can be shorter than the largest differencing lag if it covers
  each fitted lead and supplies an eligible training row for each one.
  Pass consecutive rows starting at the current origin, with the same
  recipe. Send each observation once.
- `update` and `refresh` keep the existing scale. A rolling refit
  learns a new one. To change the recipe, fit a fresh model on history.
- Supply observations for every fitted series when calling `update`.
  For staggered arrivals, pass `model.to_local()` to the
  [incremental regression helper](partial-updates.md).

See [checkpoint and update options](distributed-fit.md),
[worker-side cross-validation](distributed-frame-cv.md) and
[weighted training](distributed-weights.md).
