# Forecast and validate from the command line

**New here?** [Forecast a spreadsheet with one command](auto.md).

Use a terminal to [compare forecasts](#compare-daily-forecasts),
[check a file for leakage](#scan-your-own-csv) or
[train on your own labels](#train-from-csv). For a reusable Python
model, start with [Predictor](predictor.md).

## Compare daily forecasts

**How close are the values, and how often does the direction match?**
Install Falak ML with Python 3.11 or later.

```sh
python -m pip install "falak-ml[forecast]"
curl --no-clobber -fsSLO https://raw.githubusercontent.com/mohamadtarabulsi/falak-ml/main/examples/daily.csv
falak-ml forecast-panel daily.csv --horizon 1 --windows 28 --direction --report --output moves
```

Open `moves/report.html`. The example uses synthetic sales at two stores.
At each of 28 cutoffs, Falak trains on the observations available then
and predicts the next day. A miss means the forecast and the actual value
disagree about up, flat or down relative to the last known value.

| Model | Wrong directions out of 56 | Mean absolute error |
| --- | ---: | ---: |
| Ridge | 5 | 3.22 |
| Direction vote | 6 | 3.73 |
| Extra trees | 7 | 3.75 |
| Repeat last week | 12 | 4.36 |

Inspect individual predictions in `moves/backtest.csv` and the next
day's forecasts in `moves/future.csv`. Replace `daily.csv` with your
own `unique_id,ds,y` data. Use `available_at` for delayed observations.

## Scan your own CSV

Use Python 3.11 or later and an empty directory for the sample.
This check runs before you fit a model.

```sh
python -m pip install falak-ml
curl --no-clobber -fsSLO https://raw.githubusercontent.com/mohamadtarabulsi/falak-ml/main/examples/observations.csv
falak-ml scan observations.csv --features signal activity
```

```json
{"features": ["signal", "activity"], "findings": [], "observations": 84, "status": "ok"}
```

In [the sample](../examples/observations.csv), `decision_time` is when you
make a prediction, `available_at` is when the inputs became known and
`label_end` is when the outcome became known. Inputs must be available
strictly before the decision. Replace `signal` and `activity` with your
features and `target` with the outcome. Keep the final holdout separate.

[Map your columns](schema.md) · [Interpret findings](leakage.md) · [Check pull requests](leakage.md#check-pull-requests-with-github-actions)

## Train from CSV

Use `observations.csv` from the scan above and a new set of output filenames.

```sh
python -m pip install "falak-ml[train]"
curl --no-clobber -fsSLO https://raw.githubusercontent.com/mohamadtarabulsi/falak-ml/main/examples/future.csv
falak-ml train observations.csv --features signal activity \
  --predictions held-out.csv --save-model baseline.joblib --record run.json
falak-ml verify run.json observations.csv
falak-ml predict future.csv --trusted-model baseline.joblib
```

Logistic regression produces **56 held-out predictions** across eight
weeks on the 84-day synthetic dataset. Its Brier score is **0.2133**,
compared with **0.2641** for predicting the fraction of positive outcomes
in each training fold. Lower scores mean smaller probability errors.

The saved model is a fresh fit for future predictions.
[Compare forecasts](#compare-daily-forecasts) from statistical and regression
models, then predict the next week for every series. Only load model
files you trust. Loading a joblib file can execute code.

## Working with your own models

| Task | Guide |
| --- | --- |
| Build features and fit a custom estimator | [Features](features.md) · [Training](training.md) |
| Compare XGBoost, LightGBM or PyTorch with a baseline | [Optional models](optional-models.md) · [Model selection](selection.md) |
| Evaluate a real forecast on 359 days of bike rentals | [Historical benchmark](historical.md) |
| Review a run or track errors as labels arrive | [HTML reports](reporting.md) · [Monitoring](monitoring.md) |
