# Bike demand at two forecast horizons

The [benchmark](../benchmarks/daily_forecasts.py) compares ridge regression
and a random forest with a weekly seasonal naive forecast. Every method
predicts the same 366 daily rental totals from January 1 to December 31, 2012.
Ridge had the lowest mean absolute error (MAE) at both horizons. The forest
beat the baseline on average at horizon 1 and fell behind at horizon 7.

| Horizon | Model | MAE | Seasonal MAE | Gap | 95% interval for gap |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Ridge | 918.004 | 1110.396 | −192.392 | [−288.558, −97.916] |
| 1 | Forest | 1014.651 | 1110.396 | −95.745 | [−213.564, +23.529] |
| 7 | Ridge | 1003.018 | 1135.678 | −132.660 | [−218.344, −48.478] |
| 7 | Forest | 1205.963 | 1135.678 | +70.285 | [−75.229, +223.418] |

All values are rentals per day. The gap is model MAE minus seasonal MAE.
Both forest intervals include zero.

Demand averaged 5,600 rentals a day. At horizon 1, total absolute error
as a share of total demand (WAPE) was 19.83% for repeating last week,
18.12% for the forest and 16.39% for ridge. A smaller error can still
matter for staffing. Check the size and frequency of the largest misses
against the spare capacity available.

The [daily refit experiment](forecast-bikes.md) compares five models and
their average on these dates. It changes the features and how often the
models are retrained, so the results belong to separate experiments.

## Reproduce the comparison

Run from the repository root with uv and curl installed.

```sh
uv sync --locked --python 3.11 --extra train
curl -fL \
  'https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip' \
  -o /tmp/bike-validation.zip
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --no-sync python benchmarks/daily_forecasts.py /tmp/bike-validation.zip
```

The script uses the [historical check's input verification](historical.md)
to verify the SHA-256 digest of `day.csv` and its 731 consecutive dates.
It reads only `dteday` and `cnt`. It checks lag values, publication times,
training membership, target dates and seasonal MAE against the source counts.

One Linux x86-64 run with Python 3.11.18 took 2.75 seconds at horizon 1
and 2.38 seconds at horizon 7. Each timer covers feature preparation,
checks, both models and intervals. It excludes loading the archive.

## When a rental count becomes usable

A forecast issued at midnight UTC on day D covers day D at horizon 1 and
day D + 6 at horizon 7. The benchmark assumes each daily total arrives at
midnight the following day. Only values published strictly before the
forecast can be used. The archive does not establish actual publication
times or revisions.

The seasonal forecast copies the most recent available total for the
target weekday. Consider the first target, Sunday, January 1, 2012.

| Horizon | Forecast issued | Count copied | Lag from decision |
| ---: | --- | --- | --- |
| 1 | January 1, 2012 | December 25, 2011 | `lag_7` |
| 7 | December 26, 2011 | December 18, 2011 | `lag_8` |

At horizon 7 the December 25 total arrives exactly at the December 26
cutoff. The forecast has to go back another week.

## Training and uncertainty

`forecasting.daily_series` builds counts from 2, 7, 8 and 14 days before
each decision, plus the sine and cosine of the target weekday.
`leaderboard.evaluate` fits ridge with training-only standardization and
a penalty of one, and a 100-tree random forest with seed 42. The first
fits use 350 resolved observations at horizon 1 and 338 at horizon 7.

Training expands every 28 days. Each horizon has thirteen 28-day test
blocks and a final two-day block. Within a block, lag values update daily
while the models stay fixed. Earlier test outcomes enter subsequent fits
only once available. No 2012 scores guide tuning. This rolling evaluation
leaves no separate holdout for confirming a model selected from the table.

The intervals use 5,000 circular bootstrap resamples of paired daily loss
differences in seven-day blocks, with seed 42. They condition on the fitted
forecasts and assume roughly stationary gaps with dependence captured by
one week. Longer dependence or seasonal shifts can make the intervals
unreliable. Each interval covers one comparison without adjustment for
selecting among models or horizons.

## Data credit

Hadi Fanaee-T (2013), [Bike Sharing](https://doi.org/10.24432/C5W894),
UCI Machine Learning Repository, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The benchmark
assigns the publication times and derives lagged counts and weekday inputs.
