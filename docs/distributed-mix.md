# Train across series with very different scales

Try `distributed_model(client, mix_rows=True)` if a pooled tree misses
an obvious split between small and large series. Distributed LightGBM
[assigns features to workers to construct split bins](https://github.com/microsoft/LightGBM/blob/master/src/io/dataset_loader.cpp#L632-L675).
With one series per worker, the worker choosing the bins for a lag might
see only one of its two ranges. Mixing gives each worker a sample of
each sufficiently large block. The default, `mix_rows=False`, avoids
this extra communication.

## Reproduce a missed split

Install `falak-ml[pooled]` on the client and workers. Save the following as
`check_mix.py` and run `python check_mix.py`. Two local worker processes
need to communicate over TCP. Each series continues at its current level
for one more day. One lag and one split can forecast both exactly.

```python
from time import perf_counter

import numpy as np
import pandas as pd
from distributed import Client
from lightgbm.dask import DaskLGBMRegressor

from falak_ml.forecast import distributed_model, fit_distributed


def series(name, observations, level):
    dates = pd.date_range(end="2025-01-01", periods=observations)
    return pd.DataFrame({"unique_id": name, "ds": dates, "y": level})


def main():
    panel = pd.concat(
        [series("a", 301, 10.0), series("b", 601, 1000.0)],
        ignore_index=True,
    )
    estimator = DaskLGBMRegressor(
        n_estimators=1,
        num_leaves=2,
        learning_rate=1.0,
        min_child_samples=5,
        random_state=0,
        verbosity=-1,
    )
    with Client(n_workers=2, threads_per_worker=1) as client:
        for trial in range(4):
            for mix in [False, True]:
                config = distributed_model(
                    client,
                    estimator=estimator,
                    lags=[1],
                    windows=[],
                    ewm=[],
                    calendar=False,
                    mix_rows=mix,
                )
                start = perf_counter()
                model = fit_distributed(panel, config)
                elapsed = perf_counter() - start
                values = model.to_local().predict()["prediction"]
                mae = np.mean(np.abs(values - [10.0, 1000.0]))
                if trial:
                    print(f"{mix=} {mae=:.5f} {elapsed=:.3f}")


if __name__ == "__main__":
    main()
```

These are local measurements with LightGBM 4.7.0, Dask and Distributed
2026.11.0 and NumPy 2.4.6. Each row summarizes three fits after one
warmup. Times cover `fit_distributed`, excluding client startup and
prediction. MAE is the mean absolute error in target units over the
two next-day forecasts.

| Python | Mix rows | MAE in all three trials | Median fit (s) | Range (s) |
| --- | --- | ---: | ---: | ---: |
| 3.11.18 | Off | 495 | 0.412 | 0.185–0.445 |
| 3.11.18 | On | 0 | 0.419 | 0.393–0.427 |
| 3.12.14 | Off | 495 | 0.391 | 0.383–0.399 |
| 3.12.14 | On | 0 | 0.395 | 0.291–0.491 |

The unmixed fits predicted the pooled mean of 670 for both series.
With mixing, both workers saw 150 examples at 10 and 300 at 1,000.
This tiny example isolates a particular failure mode. Worker placement
can already put both ranges on one worker. Timing variation here exceeds
the difference in medians. Compare both settings on the same
[rolling windows](distributed-frame-cv.md) before choosing one.

## What moves and when

1. Workers build lags and apply release cutoffs on complete histories.
   Each eligible row keeps its features, target and any
   [sample weight](distributed-weights.md) together.
2. With `B` source blocks and `N` eligible rows, Falak chooses
   `W = min(B, worker_count, N // 2)` destinations. Mixing is skipped
   if fewer than two destinations are available. Within each source,
   consecutive groups of `W` rows use a fixed permutation seed per
   block. A simple stride could send every other day to the same worker.
3. Workers split the rows locally and send each row to one destination.
   The next source continues where the previous one stopped. Destination
   sizes differ by at most one row. Falak joins slices in source order
   without collecting the training matrix on the driver.

Budget for up to `B * W` slice tasks, worker memory for slices and joined
arrays, and a transfer of up to one training matrix before LightGBM
starts. Here the 900 rows of two float64 values occupy 14,400 bytes.
With one original block per worker, 7,200 bytes of those values change
workers. This calculation excludes task metadata, serialization and
subsequent scheduler transfers. Prefer modest partition counts.

The permutation is repeatable for fixed ordered blocks and destination
count. Changing partitioning, worker placement, LightGBM ranks or thread
counts can still change a fitted tree. The option applies to training,
including [refits and refreshed trees](distributed-fit.md), and separates
tuning cache entries. A [saved model](distributed-frame.md) can still
predict offline without mixing or contacting the cluster.

## Does it help on real series?

On the [M4 weekly and hourly holdouts](compare-global.md), scaling each
series before fitting made a larger difference than mixing rows. Scaling
alone cut hourly mean absolute error by 64% and reduced direction misses
by 2,704. On weekly data it reduced absolute error by 15% but added 49
direction misses. Mixing without scaling gave the fewest weekly misses of
these four settings.

| Task | Scale | Mix rows | MAE | MASE | Wrong directions | Fit (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Weekly | Off | Off | 407.50 | 0.678 | 1,946 | 1.711 |
| Weekly | Off | On | 407.00 | 0.690 | 1,906 | 1.399 |
| Weekly | On | Off | 348.20 | 0.583 | 1,995 | 1.670 |
| Weekly | On | On | 342.76 | 0.580 | 1,982 | 1.731 |
| Hourly | Off | Off | 964.72 | 10.073 | 4,513 | 1.771 |
| Hourly | Off | On | 1,064.81 | 9.351 | 4,546 | 1.643 |
| Hourly | On | Off | 347.45 | 1.573 | 1,809 | 1.884 |
| Hourly | On | On | 346.94 | 1.555 | 1,823 | 2.013 |

Each cell is the median of [three runs](../benchmarks/results/m4-distributed.csv)
on Python 3.11 with two single-threaded Dask workers, two partitions and
100 LightGBM trees. Runs alternate the order of the four fits. Timing
covers `fit_distributed`, excluding client startup and local prediction.
Worker scheduling can affect the fitted trees.

Each model uses lags 1, 2, 3 and the three lags centered on a seasonal
cycle of 52 weeks or 24 hours. MAE is in the original units. MASE divides
each absolute error by that series' mean in-sample seasonal difference in
absolute value. Direction compares each lead with the last observation,
counting a flat value as a third direction. There are 4,667 weekly and
19,872 hourly predictions per run. Test labels are read after all fits
and forecasts for the task.

[Download the four M4 CSVs](compare-global.md#reproduce) into `/tmp/m4`,
then run from the checkout.

```bash
uv run --locked --extra pooled python -m benchmarks.m4_distributed \
    /tmp/m4 --repeats 3 --output /tmp/m4-results.csv
```
