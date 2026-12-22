# Forecasting a home's electricity use with Falak, Darts and MLForecast

Can yesterday's pattern or last week's pattern improve a tree forecast?
On 14 days of appliance readings, [Falak's blend](blends.md) reduced
mean absolute error from **254.98 to 250.17 Wh per hour** and made 14 fewer
direction mistakes. It also had higher root mean squared error (RMSE),
which puts more weight on large misses.

All three libraries produced identical Extra Trees forecasts across the
336 test hours. The improvement came from adding seasonal forecasts and
learning their weights separately for each hour of the day.

| Forecast | MAE (Wh) | RMSE (Wh) | WAPE | Direction correct | Misses | 90% coverage | Mean width (Wh) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeat after 24 hours | 307.11 | 535.51 | 49.86% | 74.70% | 85 | 88.99% | 1,580 |
| Repeat after 168 hours | 269.61 | 496.78 | 43.77% | 75.89% | 81 | 90.48% | 1,508 |
| Falak Extra Trees | 254.98 | 434.19 | 41.39% | 78.57% | 72 | 86.61% | 1,138 |
| Darts Extra Trees | 254.98 | 434.19 | 41.39% | 78.57% | 72 | 86.61% | 1,138 |
| MLForecast Extra Trees | 254.98 | 434.19 | 41.39% | 78.57% | 72 | 86.61% | 1,138 |
| Falak blend | 250.17 | 451.89 | 40.61% | 82.74% | 58 | 89.29% | 1,319 |

Weighted absolute percentage error (WAPE) divides total absolute error by
total observed energy. A direction miss means the prediction and actual
disagreed on up, down or flat relative to the **last reading available at
midnight**. Every lead in that day's forecast shares this reference.

The blend's intervals covered 300 of 336 observations, compared with 291
for the trees, at the cost of 181 Wh more width on average. All forecasts
use the same Falak interval method. With only one home and 14 daily
forecast origins, these differences may change on a different household
or fortnight.

## Reproduce the comparison

Run the [benchmark](../benchmarks/forecast_energy.py) from the repository
root. The first run downloads the source archive. Add `--offline` to
reuse the verified cache.

```sh
uv sync --locked --python 3.11 --extra forecast --group benchmarks
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --no-sync python -Werror -m benchmarks.forecast_energy \
  --cache-dir /tmp/fv-energy
```

The run used Darts 0.48.1, MLForecast 1.1.0 and scikit-learn 1.9.1.
It prints the scores and the largest absolute prediction difference
between each external model and Falak's trees in watt-hours.

## What each model knew at midnight

1. Sum six ten-minute appliance readings per hour. Remove the two partial
   days, retaining January 12 through May 26, 2016. Preserve the source
   clock and label each hour by its start. The experiment assigns release
   times at the end of each hour because the source omits publication times.
2. Use readings released strictly before midnight. The latest eligible
   hour starts at 22:00 the preceding day. Forecast the missing 23:00
   hour first, then the 24 hours starting at midnight. Only the latter
   24 forecasts count toward the scores.
3. Refit each tree model daily on the expanding history. All use the same
   scikit-learn regressor with 32 trees, a minimum of five samples per
   leaf, all features available at each split and seed 2026. Inputs are
   energy lags of 168, 48, 25, 24, 3, 2 and 1 hours. Each prediction feeds
   the next step. The 24-hour baseline also reuses its prediction for
   the missing 23:00 hour when forecasting the last hour of the day.
4. Start forecasts on April 15 and use the first 28 days to accumulate
   errors. Evaluate May 13–26. At each midnight the blend learns weights
   for Falak's trees and the two seasonal forecasts by minimizing MAE on
   previously released outcomes. Earlier test outcomes enter the history
   as they become available.
5. Calibrate symmetric 90% intervals from each method's own released
   absolute errors at each lead. On May 13 there are 28 errors per lead
   except at 23:00, where the most recent outcome is still unavailable
   and only 27 qualify.

## Data and license

Luis Candanedo (2017), [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G),
UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [dataset loader](datasets.md) verifies the archive on download and
reuse. The script pins the license and SHA-256 digest
`2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a`.
