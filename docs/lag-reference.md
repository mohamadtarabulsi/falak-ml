# Comparing lag features with MLForecast

All six cases matched across 262,144 rows, including the missing values at
the start of each series. The 49 feature columns across the cases give
**12,845,056 comparisons**. The same panel appears in each case, so these
cells do not represent independent observations.

## Reproduce the comparison

From the repository root on Linux or macOS, run the
[benchmark](../benchmarks/lag_reference.py) with the locked dependencies.

```sh
uv run --locked --group benchmarks --extra forecast python \
    benchmarks/lag_reference.py
```

Each engine must return `unique_id` and `ds` in the original order. The
script compares the last repetition from each process. It checks that the
generated feature names match after expanding MLForecast's `partby_` prefix
to `partition_by_`. It then compares every cell with
`numpy.testing.assert_allclose`, using absolute and relative tolerances of
`1e-9` and allowing NaNs only in matching positions.

## What the cases measure

The generator uses `numpy.random.default_rng(2452)` and draws standard
normal targets. Each of 256 series has 1,024 daily rows from 2016-01-01,
sorted by series and date. The series index modulo 16 assigns a region.

- **local** calculates features separately for each series.
- **pooled** keeps the individual observations from all series in a region
  at each timestamp.
- **sum** first sums targets in each region on each date and then applies
  the transforms to the totals.

With `split=True`, a row's state selects the matching historical state
within the window. The generator draws states uniformly from 0 through 3.
Falak receives `known_at=2015-01-01` for these states. In the partitioned
exponentially weighted mean, decay advances only on dates with matching
observations.

Each case uses lag one for seven transforms. These are the rolling mean
and standard deviation over 28 days, rolling minimum and maximum over
14 days, seasonal rolling mean over four weekly offsets, and expanding
mean and standard deviation. The local and sum cases add an exponentially
weighted mean with `alpha=0.25`. Only unsplit local also includes the raw
lags 1, 7 and 28.

## Measurements

CPU and wall times are medians of three calls in seconds. Peak is the
process's resident memory high-water mark in MiB. Delta is its increase
from just before the first call. Both memory columns can reflect retained
allocator memory. Neither counts bytes allocated by a transform.

| Scope | Split | Engine | CPU (s) | Wall (s) | Peak (MiB) | Delta (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| local | False | mlforecast | 0.081 | 0.081 | 276.3 | 52.1 |
| local | False | falak | 0.073 | 0.073 | 230.5 | 42.8 |
| pooled | False | mlforecast | 1.232 | 1.232 | 329.4 | 103.8 |
| pooled | False | falak | 0.124 | 0.128 | 233.2 | 42.8 |
| sum | False | mlforecast | 1.273 | 1.290 | 334.1 | 108.4 |
| sum | False | falak | 0.089 | 0.125 | 226.7 | 36.9 |
| local | True | mlforecast | 10.187 | 12.773 | 366.2 | 139.9 |
| local | True | falak | 0.681 | 0.848 | 321.0 | 129.5 |
| pooled | True | mlforecast | 3.067 | 3.102 | 350.9 | 122.9 |
| pooled | True | falak | 0.887 | 0.905 | 322.2 | 128.4 |
| sum | True | mlforecast | 3.258 | 8.127 | 348.7 | 120.3 |
| sum | True | falak | 0.467 | 0.476 | 293.5 | 99.9 |

This run used Linux 6.18.64 on x86-64, glibc 2.41, Python 3.12.14,
NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1, MLForecast 1.1.0 and
CoreForecast 0.0.20.

Each case runs MLForecast first and Falak second in fresh spawned
processes with single-thread settings. CPU time uses `process_time`,
wall time uses `perf_counter` and memory uses `getrusage(RUSAGE_SELF)`.
MLForecast constructs a new forecasting object with a Ridge estimator
and calls `preprocess(dropna=False)` each time. Falak calls
`lag_features`, `grouped_lag_features` or `partitioned_lag_features`.
The timing includes any lazy initialization in the first call. It excludes
module imports, data generation, transform specifications, explicit garbage
collection between calls, serialization and correctness checks.

Falak used less CPU time and had a lower process peak in each case in
this run. The increase over the starting high-water mark was larger
for Falak in split pooled mode. The small difference in unsplit local
time can change sign on another run. System load can strongly affect wall
time, especially for split sum in this table. These measurements cover
feature generation on a complete synthetic panel. They say nothing about
fitting time, prediction quality, irregular observations or delayed data.

## Optional rolling quantile

`--quantile` adds a lag-one rolling 25th percentile over 14 days in
each case. The table above excludes it. To check that path quickly, run

```sh
uv run --locked --group benchmarks --extra forecast python \
    benchmarks/lag_reference.py --series 32 --dates 127 --repeats 1 --quantile
```

This smaller check matched all 223,520 cells (55 features across the six
cases, 4,064 rows per feature) on both Python 3.11 and 3.12.
