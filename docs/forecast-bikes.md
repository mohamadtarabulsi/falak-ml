# Forecasting daily bike rentals with Falak, Darts and MLForecast

Averaging five forecasts gave a mean absolute error (MAE) of **883 rentals
per day** across the 366 days of 2012. That's a 20.5% reduction compared
with repeating last week's count. Demand averaged 5,600 rentals per day.
The ensemble still missed by more than 1,000 rentals on 120 days.

| Forecast | MAE | WAPE | MAE minus weekly | 95% interval for gap |
| --- | ---: | ---: | ---: | ---: |
| Equal-weight average | 882.617 | 15.761% | −227.779 | [−313.784, −146.381] |
| Falak direct ridge | 907.093 | 16.198% | −203.303 | [−308.783, −101.975] |
| Darts linear regression | 914.871 | 16.337% | −195.525 | [−305.894, −91.457] |
| MLForecast ridge | 914.871 | 16.337% | −195.525 | [−305.894, −91.457] |
| Falak adaptive demand | 922.197 | 16.468% | −188.199 | [−295.143, −81.246] |
| Repeat last week | 1,110.396 | 19.829% | 0 | Reference |

MAE and its gaps are in rentals per day. Weighted absolute percentage
error (WAPE) divides total absolute error by total observed rentals.
For context, [the earlier ridge model](daily-benchmark.md) scored
918.004 MAE on these dates with a different feature set and 28-day refits.

## Reproduce the results

From the repository root, run the [benchmark](../benchmarks/forecast_bikes.py)
in the locked environment. Omit `--predictions` to print only the summary.

```sh
uv sync --locked --python 3.11 --extra forecast --group benchmarks
curl -fL \
  'https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip' \
  -o /tmp/bike-validation.zip
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --no-sync python benchmarks/forecast_bikes.py \
  /tmp/bike-validation.zip --predictions /tmp/bike-predictions.csv
```

The script checks the SHA-256 digest and all 731 dates in `day.csv`.
It verifies the training cutoff, training size, scored dates, actuals,
weekly baseline and equal weights. The exported CSV includes each day's
forecast origin, final training date, actual and prediction for every model.

## What each model can see

At midnight UTC on day D, predict that day's total. The experiment assigns
each count a release time of midnight the next day. Only releases strictly
before the forecast qualify, so the latest count is from D−2. Each model
predicts both D−1 and D, and only D is scored. For January 1, 2012, training
ends December 30, 2011, and the weekly forecast copies December 25.

Every model fits afresh each day using the same expanding history. The
only source columns are date and rental count. The archive contains
observed weather, which would be unavailable at forecast time. The
benchmark excludes it. The assigned release times are hypothetical.

- **Weekly** repeats the count from seven days before D.
- **Darts** and **MLForecast** use the [benchmark helpers](../benchmarks/reference_models.py)
  with count lags 1, 2, 7 and 14. Each feeds its prediction for D−1 back
  into the model to predict D. The Darts linear model and the MLForecast
  ridge model give nearly identical results on these unscaled counts.
- **Direct ridge** fits a [separate model for each lead](regression.md).
  Inputs include lags 1, 2 and 7 relative to the first unknown day,
  seven-day mean and standard deviation, an exponentially weighted mean
  with weight 0.3, and calendar features.
- **Adaptive demand** chooses the 14-day median, the 28-day mean or the
  mean of the last four matching weekdays. For each lead, it replays
  forecasts against up to 84 recent, resolved outcomes and takes the
  candidate with the smallest MAE. Ties follow the order above. The
  candidates and lookback were chosen using 2011 data.
- **Equal-weight average** gives each of the five predictions 20% weight.
  The two nearly identical lag regressions therefore have 40% combined.

## How much of the difference is clear?

The average beat both adapter configurations by 32.254 rentals per day.
The paired 95% interval for average minus either adapter runs from −65.979
to +2.205 rentals. The interval against direct ridge runs from −63.816
to +17.959. Both include zero. These results support an improvement over
the weekly baseline and leave the ordering among the stronger models
uncertain. Each library supports many more configurations.

The script resamples daily differences in absolute error in 14-day
circular blocks with seed 42 and 5,000 draws. Each percentile interval
conditions on the fitted forecasts. Longer dependence or changing
seasonality can affect coverage. The intervals apply separately to
each comparison, without adjustment for picking the lowest MAE.
The 2012 dates were already public benchmark data. Confirm any model
choice on a fresh period before relying on it.

## Data credit

Hadi Fanaee-T (2013), [Bike Sharing](https://doi.org/10.24432/C5W894),
UCI Machine Learning Repository, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The benchmark
derives release times, calendar features and lagged counts.
