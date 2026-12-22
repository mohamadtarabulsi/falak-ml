# How well do combined prediction intervals work?

On the M4 weekly and hourly series, using all three quantiles as
inputs reduced Falak's median error and wrong directions. The [pooled
stack](#use-all-quantiles-as-inputs) had the lowest median error in both
groups. It made 235 fewer weekly direction mistakes and 134 more hourly
ones than the sorted 256-round AutoGluon pooled stack.

## Fit each level separately

The interval runs from the 10th to the 90th percentile, so the coverage
target is 80%. A cell is one series at one forecast step. A crossing
occurs when the three predicted quantiles in a cell are out of order.
Each sorted row is the corresponding raw prediction with its three
numbers put in increasing order before scoring.

| Weekly, 4,667 cells | Median MAE | Wrong directions | Coverage | Mean width | Crossings | WQL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal average | 393.97 | 2,015 | 83.82% | 1,568 | 0 | 0.05024 |
| AutoGluon 32 | 1,265.75 | 2,085 | 86.05% | 6,807 | 11 | 0.16581 |
| AutoGluon 32 sorted | 1,265.73 | 2,085 | 86.05% | 6,807 | 0 | 0.16581 |
| AutoGluon 256 | 359.00 | 1,839 | 64.00% | 1,410 | 1,263 | 0.04968 |
| AutoGluon 256 sorted | 344.14 | **1,758** | 69.02% | 1,464 | 0 | 0.04708 |
| Falak 32 | **343.66** | 1,786 | 77.29% | 1,083 | 0 | **0.04129** |

| Hourly, 19,872 cells | Median MAE | Wrong directions | Coverage | Mean width | Crossings | WQL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal average | 442.66 | 2,042 | 91.41% | 2,104 | 0 | 0.04018 |
| AutoGluon 32 | 4,532.07 | 4,754 | 92.08% | 10,237 | 412 | 0.32874 |
| AutoGluon 32 sorted | 4,529.69 | 4,739 | 92.60% | 10,247 | 0 | 0.32840 |
| AutoGluon 256 | 489.39 | 1,706 | 80.10% | 5,488 | 1,970 | 0.07438 |
| AutoGluon 256 sorted | 479.09 | **1,683** | 81.57% | 5,506 | 0 | 0.07373 |
| Falak 32 | **398.37** | 1,732 | 86.05% | 2,040 | 0 | **0.03771** |

Weekly MAE for the sorted 256-round stack and Falak differed by just
0.48. The hourly difference is larger. Falak's intervals were narrower
on average and covered fewer weekly observations than the target. AutoGluon's
sorted 256-round intervals came closer to the hourly target.

## What the experiment compares

The [script](../benchmarks/m4_quantiles.py) fits two ensemble learners on
the same candidate predictions. It checks the raw feature tables
element by element. This isolates how the learners combine forecasts.
The experiment does not select a portfolio from either model library.

1. Use the 359 weekly series with a 13-week horizon and 414 hourly
   series with a 48-hour horizon. Reserve two consecutive horizons at
   the end of each training history to fit the stacks.
2. At each origin, use only history through that date. Repeat the last
   cycle of length 1, 4, 13 or 52 weeks, or 1, 24, 48 or 168 hours.
   Add the corresponding empirical quantile of one-cycle changes,
   multiplied by the square root of the number of cycles ahead.
3. Fit AutoGluon 1.6.1's `PerQuantileTabularEnsembleRegressor` with
   LightGBM at 32 and 256 rounds. Supply medians to its separate mean
   regressor and score only its quantile outputs. Falak uses 32 depth-two
   scikit-learn trees per level to correct the equal average. It centers
   inputs at the last observed value of each series and sorts the outputs.
   The algorithms and training costs differ even at equal rounds.
4. Freeze forecasts for both groups before loading either test set.
   Count up, down and flat relative to the last observation with a
   `1e-9` tolerance. Count both interval endpoints as covered.
   WQL is twice the pinball loss summed over cells, averaged over the
   three quantiles and divided by the sum of absolute observations.

## Use all quantiles as inputs

In this second experiment each prediction can depend on all twelve
inputs, the four candidates' lower, median and upper forecasts. AutoGluon's
`TabularEnsembleRegressor` also gets four duplicate medians for the mean
forecasts. The benchmark checks the remaining twelve features for equality.
Falak scales changes from the last observation by the largest absolute
candidate change in that row. It fits one 64-round histogram gradient
boosting model per level, reverses the scaling and sorts the outputs.
The [stack guide](stack.md) explains how to fit it on your own data.

| Weekly | Median MAE | Wrong directions | Coverage | Mean width | Crossings | WQL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AutoGluon 64 | 545.79 | 1,847 | 85.60% | 4,231 | 103 | 0.09026 |
| AutoGluon 64 sorted | 545.51 | 1,846 | 85.75% | 4,232 | 0 | 0.09018 |
| AutoGluon 256 | 344.62 | 1,715 | 63.47% | 1,255 | 465 | 0.04876 |
| AutoGluon 256 sorted | 342.21 | 1,701 | 64.24% | 1,263 | 0 | 0.04836 |
| Falak pooled | 302.25 | 1,466 | 71.89% | 744 | 0 | 0.03564 |
| Falak pooled + CQR | 302.25 | 1,466 | 76.73% | 797 | 0 | 0.03558 |
| Falak pooled + scaled CQR | 302.25 | 1,466 | 78.25% | 879 | 0 | 0.03544 |

| Hourly | Median MAE | Wrong directions | Coverage | Mean width | Crossings | WQL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AutoGluon 64 | 2,817.39 | 3,145 | 87.34% | 8,858 | 1,493 | 0.21126 |
| AutoGluon 64 sorted | 2,815.41 | 3,145 | 89.55% | 8,865 | 0 | 0.21100 |
| AutoGluon 256 | 529.62 | 1,567 | 78.53% | 5,653 | 1,267 | 0.07813 |
| AutoGluon 256 sorted | 526.90 | 1,556 | 79.49% | 5,661 | 0 | 0.07785 |
| Falak pooled | 352.43 | 1,690 | 80.86% | 1,271 | 0 | 0.03302 |
| Falak pooled + CQR | 352.43 | 1,690 | 79.93% | 1,272 | 0 | 0.03302 |
| Falak pooled + scaled CQR | 352.43 | 1,690 | 78.75% | 1,267 | 0 | 0.03501 |

The pooled stack reduced weekly median MAE from 343.66 to 302.25 and
hourly median MAE from 398.37 to 352.43 compared with Falak's first stack.
The weekly interval became too narrow. We checked whether a calibration
forecast made one block earlier could help.

* Reserve the last training horizon for calibration. Generate predictions
  for it with the same two-block fitting procedure rolled back one horizon.
  This needs one extra block of history, leaving 294 weekly and 414 hourly
  series. Refit on the original two blocks for the final forecast.
* Pool the earlier errors within each frequency and adjust each tail with
  [conformalized quantile regression](cqr.md). Scaled CQR divides each
  error by the interval width, floored at `1e-6`, and restores the
  forecast's own scale. Both adjustments keep the median exactly fixed.
* Score all 773 series. Scaled CQR raised weekly coverage by 6.36
  percentage points at the cost of 135 units of extra mean width. Hourly
  coverage moved farther from the target. Plain CQR was within a tenth
  of a percentage point of the hourly target.

We developed the second experiment after seeing the first results.
These comparisons reuse the same M4 test sets. For an independent
assessment, choose the stack and calibration on earlier windows and
reserve a new period for evaluation.

## Reproduce

Follow the [M4 environment instructions](m4-ensemble.md#reproduce-on-cpu)
for the data and isolated Python environment. Run from the repository root.

```sh
uv pip install --python /tmp/m4-env/bin/python lightgbm==4.7.0
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /tmp/m4-env/bin/python -Werror -m benchmarks.m4_quantiles /tmp/m4 \
    --output /tmp/m4/quantiles.csv
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /tmp/m4-env/bin/python -Werror -m benchmarks.m4_quantiles /tmp/m4 \
    --pooled --output /tmp/m4/pooled.csv
```

The CSV gives one row per method and series. To recompute WQL, sum
`loss` and divide by the sum of `volume` within the method and group.
