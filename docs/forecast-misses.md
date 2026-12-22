# Predicting the direction of weekly U.S. gasoline supply

The vote, equal-weight average and default MAE selector each got **127 of
156 moves right** from 2018 through 2020. The direction selector got 126
right. Repeating the value from 52 weeks ago got 121 right. On these
weeks, optimizing for direction did not improve on the default selector.

A miss means predicting the wrong direction relative to the **last
released value**. Up, down and unchanged are distinct outcomes. There
were 86 increases, 70 decreases and no unchanged outcomes. A forecast
that always picked up would have missed 70 times. Always picking down
would have missed 86 times.

| Forecast | Wrong directions | Miss rate | Accuracy | MAE |
| --- | ---: | ---: | ---: | ---: |
| Direction vote | 29 | 18.59% | 81.41% | 316.61 |
| Equal-weight average | 29 | 18.59% | 81.41% | 319.07 |
| Default MAE selector | 29 | 18.59% | 81.41% | 320.81 |
| Falak direct ridge | 30 | 19.23% | 80.77% | 319.44 |
| Direction selector | 30 | 19.23% | 80.77% | 328.53 |
| MAE selector including vote | 30 | 19.23% | 80.77% | 329.24 |
| Repeat 52 weeks ago | 35 | 22.44% | 77.56% | 574.70 |
| MLForecast with Extra Trees | 38 | 24.36% | 75.64% | 361.25 |
| Falak direction classifier | 43 | 27.56% | 72.44% | 339.16 |
| Darts linear regression | 49 | 31.41% | 68.59% | 340.03 |
| Trailing four-week mean | 52 | 33.33% | 66.67% | 392.11 |

Mean absolute error (MAE) is in thousands of barrels per day. For the
week ending January 5, 2018, the vote predicted 8,998 against a reference
of 9,485. The actual value was 8,814. The forecast got the decrease
right and missed the level by about 184,000 barrels per day.

## Reproduce the comparison

Run the [benchmark](../benchmarks/forecast_misses.py) from the repository
root. The optional CSV includes the reference, training cutoff, prediction,
actual, direction miss and selected model for each scored forecast.

```sh
uv sync --locked --python 3.11 --extra forecast --group benchmarks
curl -fL \
  'https://raw.githubusercontent.com/unit8co/darts/0.48.1/datasets/us_gasoline.csv' \
  -o /tmp/us_gasoline.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --no-sync python benchmarks/forecast_misses.py \
  /tmp/us_gasoline.csv --predictions /tmp/gasoline-forecasts.csv
```

## What was known each Friday

The [EIA series](https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?f=W&n=PET&s=wgfupus2)
measures U.S. finished motor gasoline supplied. The script checks the
SHA-256 digest of the [Darts snapshot](https://github.com/unit8co/darts/blob/0.48.1/datasets/us_gasoline.csv)
and leaves out the partial year 2021.

Each forecast starts at 00:00 UTC on the Friday before the target week
ends. The [reporting period](https://www.eia.gov/petroleum/supply/weekly/pdf/wpsr-methodology.pdf)
runs Friday to Friday. We model the [usual Wednesday release](https://www.eia.gov/petroleum/supply/weekly/schedule.php)
at 16:00 UTC after each week ends. This simplified calendar omits holiday
delays. The snapshot cannot reconstruct historical data revisions.

For example, on December 29, 2017 the latest released week ended
December 22. The models forecast the unpublished week ending December 29
and the week ending January 5. Only January 5 counts toward the score.
This is one scored week with a one-week gap in the available data.

Each model refits on the latest 520 released observations. The first 52
forecasts, covering 2017, give the selectors a history of errors. The
evaluation covers every Friday in 2018–2020. Model settings were fixed
before evaluating these dates. Later forecasts can learn from earlier
weeks once their values are released.

### What if reports arrive a week later?

Append `--extra-week` to the command to delay every release by seven
days while keeping the same forecast dates and model settings. The
vote missed 38 moves, the average 40, the default selector 41 and the
direction selector 44. Always picking up missed 75.

The latest release is now three weeks behind the target. That changes
both the training data and the direction being scored. For 43 of the
156 weeks the actual move changed sign. Even the annual repeat went
from 35 to 46 misses with identical point predictions.

## What each forecast uses

The six inputs, in tie-breaking order, are the annual repeat, four-week
mean, Darts, MLForecast, direct ridge and direction classifier. The
comparison measures these configurations on one series. The adapters
use different features and estimators.

- Darts uses its linear regression model with lags 1, 2, 7 and 14.
- MLForecast uses 32 extremely randomized regression trees with at least
  five samples per leaf and lags 1, 2, 3, 4, 51, 52 and 53.
- Falak fits a separate ridge model per lead with the same lag list,
  four- and thirteen-week means and standard deviations, an exponential
  mean and calendar features.
- Falak's direct classifier uses 32 extremely randomized trees per lead,
  lags 1, 2 and 7, a seven-week window and calendar features. Its point
  forecast adds the historical median change for the chosen direction
  and lead to the reference.

The average assigns each input one sixth of the weight. The vote takes
the most common direction and returns the lower median forecast among
models voting for it. The first input with a tied winning direction
breaks a tie.

The default selector minimizes cumulative absolute error over the six
inputs and their average. With `direction=True`, it also considers the
vote and minimizes cumulative misses, breaking ties by MAE. Both use
only results released before each decision. The script independently
checks both selections. A diagnostic row, `mae_with_vote`, gives MAE the
same candidates as direction selection to isolate the scoring rule.

## How much did selection change the miss rate?

The direction selector missed **0.64 percentage points more** than the
default selector. The paired 95% bootstrap interval runs from −1.28 to
+3.21 points. Against MAE with voting available the difference was
0.00 points [−1.92, +1.92]. Against the annual repeat it was −3.21
points [−8.97, +2.56].

The script resamples paired weekly differences in circular 13-week
blocks, 5,000 times with seed 42. The percentile intervals describe
variation in these weeks, including the abrupt changes in 2020. All
three include zero, so this replay gives little evidence of a consistent
advantage for either selection rule.
