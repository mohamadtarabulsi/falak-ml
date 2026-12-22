# Should ensemble weights change with the forecast horizon?

One set of weights gave the lowest mean absolute error on both M4
holdouts. AutoGluon and Falak agreed to six decimals with global weights.
Learning separate weights for each forecast step reduced scaled error
on hourly data, but increased raw error and direction misses.

## Results on the published test sets

| Weekly method | MAE | MASE | Wrong directions |
| --- | ---: | ---: | ---: |
| Repeat latest | 347.99 | 0.623 | 4,638 / 4,667 |
| Repeat 4 weeks | 401.52 | 0.680 | 2,715 / 4,667 |
| Repeat 13 weeks | 480.95 | 0.802 | 2,448 / 4,667 |
| Repeat 52 weeks | 727.24 | 1.221 | 2,072 / 4,667 |
| Equal weights | 384.27 | 0.662 | **2,043** / 4,667 |
| AutoGluon global | **333.20** | **0.587** | 2,095 / 4,667 |
| Falak global | **333.20** | **0.587** | 2,095 / 4,667 |
| Falak per lead | 339.66 | 0.590 | 2,195 / 4,667 |

| Hourly method | MAE | MASE | Wrong directions |
| --- | ---: | ---: | ---: |
| Repeat latest | 1,218.06 | 11.608 | 19,682 / 19,872 |
| Repeat 24 hours | 353.86 | **1.193** | 2,338 / 19,872 |
| Repeat 48 hours | 399.85 | 1.442 | 2,326 / 19,872 |
| Repeat 168 hours | 445.47 | 2.867 | 2,567 / 19,872 |
| Equal weights | 398.08 | 3.598 | 1,969 / 19,872 |
| AutoGluon global | **261.68** | 1.957 | **1,936** / 19,872 |
| Falak global | **261.68** | 1.957 | **1,936** / 19,872 |
| Falak per lead | 302.35 | 1.747 | 1,956 / 19,872 |

Why did hourly MAE and MASE move in opposite directions? Per-lead
weights lowered MAE on 220 of 414 hourly series. The losses on a few
large series outweighed many small gains. On H121 and H57 alone, MAE
rose by 3,184 and 2,782 units respectively. Across the panel, MAE rose
15.5% while MASE fell 10.7% relative to global weights. Repeating
yesterday scored best on hourly MASE but made 402 more direction
mistakes than the global blends.

## Comparing the same forecasts

The [benchmark](../benchmarks/m4_ensemble.py) fits AutoGluon's
[TimeSeriesPredictor](https://auto.gluon.ai/stable/api/autogluon.timeseries.TimeSeriesPredictor.fit.html)
and Falak's [blend](blends.md) on the published
[M4](https://github.com/Mcompetitions/M4-methods) training sets.
The goal is to isolate how the weights affect point forecasts.

| Split | Series | Steps per forecast | Seasonal lags | Training rows per series |
| --- | ---: | ---: | --- | ---: |
| Weekly | 359 | 13 | 1, 4, 13, 52 | 80 |
| Hourly | 414 | 48 | 1, 24, 48, 168 | 266 |

A lag of 1 repeats the latest observation. A lag of 24 repeats the last
24 observations in order, cycling if necessary. Both libraries receive the
same tail of each series, aligned on relative dates without calendar
features. Earlier values cannot affect these candidates. The first
validation origin leaves two more observations than the longest lag.
With exactly one cycle,
[AutoGluon 1.6.1](https://github.com/autogluon/autogluon/blob/1.6.1/timeseries/src/autogluon/timeseries/models/local/abstract_local_model.py#L236-L257)
uses the latest value instead of repeating the cycle. The benchmark's
parity check detected this on weekly data before scoring.

Both libraries forecast the final two nonoverlapping blocks of training
data from expanding histories. Each block spans one full horizon. The
second origin has access to the first block's outcomes. Both greedy
ensembles get 100 rounds to minimize mean absolute error (MAE) over
these validation predictions. AutoGluon's `GreedyEnsemble` and Falak's
global blend use one set of weights per split. Falak's per-lead blend
fits a separate set for each step, pooled across series. The equal blend
simply averages the four candidates.

The script requires identical series, dates and candidate predictions
on both validation windows and the final forecast. All 294,468 candidate
predictions matched exactly. The script freezes ensemble predictions
for both splits before opening either test file.

## Reading the scores

Each series contributes one held-out origin. Lower is better in all
columns. Raw MAE gives larger-scale series more influence over the choice
of weights. Scaled error (MASE) divides each series' MAE by its mean
absolute seasonal change over the full training file, then averages
across series. We use 52 weeks and 24 hours as the respective periods,
matching the [ridge comparison](compare-global.md). These are study
metrics. Use the competition code for official M4 scores.

A direction miss means the forecast and observation disagree on up, down
or flat relative to the final training value. Changes of at most
`1e-9` units count as flat to absorb floating-point roundoff. The
selection objective optimizes value error alone.

The paired MASE difference (Falak per lead minus AutoGluon global)
was +0.003 weekly and −0.210 hourly. The 95% bootstrap intervals were
[−0.007, +0.012] and [−0.265, −0.154], respectively. The script resamples
whole series with replacement 2,000 times using seed 42. Each draw keeps
all leads together and the fitted weights fixed. These intervals assume
independent series and omit variation across training windows or new
forecast origins. The comparison covers these specific ensemble settings.

## Reproduce on CPU

Download the four CSV files using the
[M4 instructions](compare-global.md) into `/tmp/m4`. The script verifies
each file against its pinned SHA-256 digest. From the repository root,
use a separate Linux environment for the external predictor.

```sh
uv venv /tmp/m4-env --python 3.11
uv pip install --python /tmp/m4-env/bin/python --torch-backend=cpu \
    autogluon.timeseries==1.6.1 torch==2.10.0+cpu xgboost-cpu==3.2.0 \
    numpy==2.4.6 scipy==1.17.1 pandas==2.3.3 scikit-learn==1.9.1
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /tmp/m4-env/bin/python -Werror -m benchmarks.m4_ensemble /tmp/m4 \
    --output /tmp/m4/ensemble.csv
```

The CSV contains one row per split, candidate or ensemble, and series.
The [offline tests](../benchmarks/test_m4_ensemble.py) exercise validation
dates, the forecast parity check and holdout metrics using small local
arrays.

For interval coverage and quantile loss on the same test dates, see the
[comparison of quantile stacks](m4-quantiles.md).
