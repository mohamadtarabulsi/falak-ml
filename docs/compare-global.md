# When does a shared model help?

A regional sales team may need a good estimate of the units to order and
the direction of the change. These can point to different winners. On the
hourly [M4](https://github.com/Mcompetitions/M4-methods) data, repeating
yesterday had the lowest symmetric percentage error among the methods
below. Separate regressions gave the fewest direction mistakes and the
lowest scaled error among these individual methods.

## Results on the published test sets

All columns measure error. Smaller is better. The weekly task has
359 series and 13 steps per series. The hourly task has 414 series and
48 steps per series. Each series contributes one forecast origin.

| Weekly method | sMAPE | Scaled absolute error | Wrong directions |
| --- | ---: | ---: | ---: |
| Repeat last year | 14.517% | 1.221 | 2,072 / 4,667 |
| Shared recursive ridge | 9.035% | 0.707 | 2,069 / 4,667 |
| Shared ridge per lead | 10.454% | 0.828 | 2,298 / 4,667 |
| Separate recursive ridge | **7.097%** | **0.455** | **1,597 / 4,667** |

| Hourly method | sMAPE | Scaled absolute error | Wrong directions |
| --- | ---: | ---: | ---: |
| Repeat yesterday | **13.912%** | 1.193 | 2,338 / 19,872 |
| Shared recursive ridge | 15.893% | 2.490 | 1,979 / 19,872 |
| Shared ridge per lead | 22.548% | 8.188 | 3,910 / 19,872 |
| Separate recursive ridge | 15.486% | **1.005** | **1,758 / 19,872** |

The shared recursive predictions agreed with matched Darts and MLForecast
configurations to within `rtol=atol=1e-7` on standardized values. The
experiment compares one configuration across implementations. The other
rows change the modeling strategy, so their differences cannot establish a
library ranking.

## Time and memory for the same ridge forecast

On 359 weekly and 414 hourly series, each library trained a shared model
and recursively predicted all leads. Each run had to match the other
libraries within the tolerance above. Falak took the least time on
these inputs. Darts used the least peak memory.

| Split | Library | Wall time (s) | CPU time (s) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: |
| Weekly | Falak | 0.147 | 0.116 | 299 |
| Weekly | MLForecast | 0.222 | 0.181 | 373 |
| Weekly | Darts | 7.792 | 7.581 | 277 |
| Hourly | Falak | 0.173 | 0.132 | 293 |
| Hourly | MLForecast | 0.270 | 0.269 | 366 |
| Hourly | Darts | 0.918 | 0.857 | 268 |

We used Falak, MLForecast 1.1.0 and Darts 0.48.1 on Python 3.11.18
under Linux (AMD EPYC 9V74, four CPUs of shared compute capacity). The
script starts a separate process for each row and limits common numerical
libraries to one thread. Times are medians of five fits and predictions
after one warm-up. Peak resident memory includes imports, data loading,
warm-up and all repetitions. Machine load affects elapsed time, so use
your own data and hardware when choosing a configuration.

## Protocol

Keep all 720,412 training observations. Remove the CSV padding after the
last observation in each series. Fit weekly and hourly series separately.
Use a common relative endpoint within each frequency and turn off calendar
features. The original CSVs supply observation order only.

Standardize each series with its training mean and population standard
deviation. All regressions use scikit-learn ridge with unit penalty and
an intercept. Use lags 1, 2, 3 and the seasonal lag plus or minus one,
including the seasonal lag itself. The period is 52 weeks or 24 hours.
Fit every model before opening the corresponding test file. The seasonal
baseline repeats the last full cycle.

- **sMAPE** averages `200 × |forecast − actual| / (|forecast| + |actual|)`.
  Two zeros contribute zero.
- **Scaled absolute error** divides the absolute error by that series'
  mean absolute seasonal change in training. These choices of season
  define this comparison. Use the competition's evaluation code to
  reproduce official standings.
- **Direction** compares both the forecast and actual with the final
  training value. Up, flat and down are distinct, even at the last lead.

## Reproduce

From the repository root, install the locked environment. To run only the
Falak methods, install `falak-ml[forecast]` and omit `--external`.

```sh
uv sync --locked --group benchmarks --extra forecast --extra test --python 3.11
mkdir -p /tmp/m4
base=https://raw.githubusercontent.com/Mcompetitions/M4-methods/6c1067e5a57161249b17289a565178dc7a3fb3ca/Dataset
for group in Weekly Hourly
do
    curl -fsSL "$base/Train/$group-train.csv" -o "/tmp/m4/$group-train.csv"
    curl -fsSL "$base/Test/$group-test.csv" -o "/tmp/m4/$group-test.csv"
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    .venv/bin/python benchmarks/m4_global.py /tmp/m4 \
    --output /tmp/m4/scores.csv --external --repeats 3
```

For the timing and memory comparison, use the same environment and
downloaded training files on Linux or macOS.

```sh
.venv/bin/python -m benchmarks.m4_resources /tmp/m4 \
    --output /tmp/m4/resources.csv --repeats 5
```

The scoring script verifies the four checksums. It reports median elapsed time
for training and prediction after a warm-up, including any required input
conversion. It checks that repeated predictions agree. Compare timings on
the same machine. The shared preprocessing, file reads and scoring are
outside the timer.

`scores.csv` includes forecasts, signed and absolute errors in original
units, and one row per method, series and lead. Use the original units
within each series. `scores-summary.csv` reports mean errors, differences
from the seasonal method and paired 95% percentile intervals. Each of
2,000 bootstrap samples draws whole series with replacement, preserving
all leads together. These intervals reflect variation across series under
an independence assumption. They cannot measure variation across origins.

For your own data see [training with unequal histories](global.md).

## Combining forecasts and checking interval coverage

A second experiment asks whether a blend can reduce both the size of an
error and the chance of getting the direction wrong. Run it on the same
four files from the repository root.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    .venv/bin/python -m benchmarks.m4_holdout /tmp/m4 \
    --output /tmp/m4/intervals.csv
```

For each series, reserve the last two horizons of training data. Fit on
the earlier history, then use the first reserved horizon to choose a
weight for separate ridge between zero and one in steps of 0.1. The
remaining weight goes to the seasonal forecast. Minimize mean scaled
absolute error plus the fraction of wrong directions. Ties favor the
seasonal forecast. Each direction is measured from the last observation
at that origin. Flat is a separate outcome.

Keep those weights fixed. Refit through the first reserved block and
predict the second. For each model and lead, pool absolute errors across
series after dividing each by the mean absolute seasonal change in its
training history. For a 90% interval, take the error at rank
`ceil(0.9 * (number of series + 1))`, counting from one. Refit on all
training observations and multiply the chosen radius by the updated
seasonal scale for each series. Both sets of predictions and interval
bounds are fixed before reading either test file.

| Series | Method | Scaled error | Wrong directions | Coverage | Scaled width | Interval score |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Weekly | Seasonal | 1.221 | 44.40% | 88.32% | 5.407 | 8.235 |
| Weekly | Separate ridge | 0.455 | 34.22% | 87.40% | 1.873 | 3.455 |
| Weekly | Pooled ridge | 0.707 | 44.33% | 89.24% | 3.240 | 4.931 |
| Weekly | Blend | 0.487 | 34.22% | 86.52% | 1.959 | 3.713 |
| Hourly | Seasonal | 1.193 | 11.77% | 90.76% | 5.115 | 7.627 |
| Hourly | Separate ridge | 1.005 | 8.85% | 90.96% | 4.578 | 7.072 |
| Hourly | Pooled ridge | 2.490 | 9.96% | 90.38% | 11.791 | 17.572 |
| Hourly | Blend | 0.940 | 8.16% | 90.82% | 4.406 | 6.993 |

Coverage counts observations between the bounds, including the endpoints.
The interval score adds 20 times the distance outside the interval to
its width and divides by the seasonal scale. Smaller scores reward narrow
intervals while penalizing misses. Pooling errors across series gives a
target for the group. Individual series can have very different coverage.

The blend avoided 137 hourly direction mistakes compared with separate
ridge and reduced scaled error by 6.5%. On the weekly split both missed
1,597 directions, separate ridge had lower error, and every method fell
short of 90% coverage. Inspect `intervals.csv` for the full set of
predictions, weights and bounds and `intervals-summary.csv` for the means.
