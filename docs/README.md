# Falak ML documentation

[Installation](install.md) · [First forecast](../README.md#your-first-forecast) · [Command line](quickstart.md) · [Model catalog](forecast-catalog.md) · [Forecasting API](forecast-api.md) · [Validation API](api/validation.md) · [All guides](guides.md)

Use Python 3.11 or later. New to Python? [Follow the steps](install.md).

```sh
python -m pip install "falak-ml[forecast,excel]"
```

Individual guides list extra dependencies for their models. Some use files from
the repository. Get them with
`git clone --depth 1 https://github.com/mohamadtarabulsi/falak-ml.git` and run
the examples from that folder. For a hosted example, open the
[forecast notebook](https://colab.research.google.com/github/mohamadtarabulsi/falak-ml/blob/main/examples/forecast.ipynb)
or the [leakage notebook](https://colab.research.google.com/github/mohamadtarabulsi/falak-ml/blob/main/examples/leakage.ipynb).

## Where should I start?

| I want to… | First step | Next step |
| --- | --- | --- |
| Put in my data and get a finished model | [Let Falak find out what it can answer](start.md) | [Decide everything yourself](advanced.md) |
| Forecast a spreadsheet with one command | [Let Falak choose everything](auto.md) | [Decide everything yourself](advanced.md) |
| Find out whether my data can be forecast | [Judge it before training](can-it-be-predicted.md) | [Fit a predictor](predictor.md) |
| Ask Claude or ChatGPT for a forecast | [Connect Falak](assistant.md) | [Read the report](auto.md#read-the-report) |
| Predict next week's sales | [Fit a predictor](predictor.md) | [Save, refit and update](predictor-refit.md) |
| Fix a messy file | [Clean it and read what changed](cleaning.md) | [Fit a predictor](predictor.md) |
| Find days or rows that are far from usual | [Look at the whole table in one go](unusual.md) | [Clean the file](cleaning.md) |
| Use a model that I saved before | [Open it and predict new rows](saved-models.md) | [Check that it still holds](check-a-model.md) |
| Decide what to order today | [Plan orders from a forecast](order-plan.md) | [Tell an empty shelf from no demand](out-of-stock.md) |
| Forecast a product without any sales | [Learn from earlier launches](new-products.md) | [Turn it into a first order](order-plan.md) |
| Check a file for future information | [Run the CSV checks](quickstart.md#scan-your-own-csv) | [Record when each value was known](forecast-exogenous.md) |
| Check past forecasts from any tool or person | [Compare them with what happened](check-forecasts.md) | [Watch new ones](monitor.md) |
| Find out if a trading strategy is skill or luck | [Give it your trades or daily results](check-strategy.md) | [Count everything you tried](trial-log.md) |
| Find out if market prices or scores are honest chances | [Compare them with what happened](check-chances.md) | [Check the model behind them](check-a-model.md) |
| Know how much a price can lose | [Measure its risk](price-risk.md) | [Read what option prices expect](option-chains.md) |
| Know if a price ends above a level | [Ask for the chance](level-chance.md) | [Check stated chances](check-chances.md) |
| Find prices that belong together | [Test every pair](prices-together.md) | [Measure the risk of each](price-risk.md) |
| Read what option prices expect | [Give it an option chain](option-chains.md) | [Check a strategy](check-strategy.md) |
| Know if an order book tells the next move | [Test it on later updates](order-books.md) | [Check a strategy](check-strategy.md) |
| Check a finished model before using it | [Pick checks and run them](check-a-model.md) | [Check for drift](monitoring.md) |
| Evaluate a model I already have | [Score existing predictions](evaluation.md) | [Inspect errors against released outcomes](explorer.md) |
| Train a classifier on my own labels | [Train from CSV](quickstart.md#train-from-csv) | [Validate a custom model](validation.md) |
| Ask in my own words | [Write the question behind the file](your-words.md) | [Pick a question from the list](start.md) |
| See what a table can predict | [Let it try every column](every-column.md) | [Choose the column yourself](tables.md) |
| Predict a column when rows have no dates | [Train on a table](tables.md) | [Choose how long to train](tables.md#choose-how-long-to-train) |
| Know when a customer will leave or a machine will fail | [Predict the time until it happens](survival.md) | [Rows still running](survival.md#predict) |
| Show each customer what to look at next | [Make lists from past orders or clicks](recommend.md) | [Build your own algorithm](build-your-own-algorithm.md) |
| Find out what a discount, price or campaign changed | [Compare similar rows](effects.md) | [Choose whom to treat](whom-to-treat.md) |
| Measure a change in one store or region | [Compare it with the others](test-by-region.md#measure-what-happened) | [Plan a test by region](test-by-region.md) |
| Split an ad budget | [See what each channel brings](marketing-spend.md) | [Confirm it with a test](test-by-region.md) |
| See which customers, products or series behave alike | [Find groups](groups.md) | [Use the groups in a forecast](groups.md#use-the-groups-in-a-forecast) |
| Use photos, documents or long texts as inputs | [Add them as columns](photos-and-documents.md) | [Choose a model to read them](photos-and-documents.md#choose-a-model) |
| Train on thousands of series or several GPUs | [Choose by size](speed-and-memory.md) | [Limit the training rows](training-budget.md) |
| Choose a model automatically | [Select a forecast](automatic.md) | [Compare a portfolio](predictor-portfolio.md) |
| Move an existing workflow to Falak | [Migration guide](migration.md), from [Darts](from-darts.md), [MLForecast](from-mlforecast.md) or [AutoGluon](from-autogluon.md) | [Check compatibility](gaps.md) |

## Prepare data and features

- **Data sources** · [CSV, Parquet and frames](forecast-panel.md) · [Clean a messy file](cleaning.md) · [Out-of-stock days](out-of-stock.md) · [Public datasets](datasets.md) · [Multiple calendars](independent.md) · [Gaps](calendar-gaps.md) · [Unequal histories](staggered-predictor.md)
- **Features** · [Build your own](features.md) · [Lag transforms](lag-reference.md) · [Grouped lags](lag-groups.md) · [Calendar effects](time-features.md) · [Future inputs](future.md) · [Inputs at different levels](input-levels.md) · [Inputs that leak the answer](input-leaks.md)
- **Validation** · [Fit preprocessing inside each fold](preprocessing.md) · [Walk-forward splits and holdouts](validation.md) · [How the checks work](algorithms.md)

## Train and compare

- **Models** · [Check model requirements](capabilities.md) · [Local time series](statistical.md) · [Direction](direction-model.md) · [Pooled regression](global.md) · [Custom estimators](regression.md) · [Categorical targets](classification.md) · [Time until something happens](survival.md)
- **Recommendations** · [Lists for each customer](recommend.md) · [Your own algorithm](build-your-own-algorithm.md)
- **Deep learning** · [Neural networks](neural.md) · [Training across series](neural-panel.md) · [Pretrained checkpoints](forecast-catalog.md#pretrained-models) · [Fine-tuning](refine.md) · [Chronos training](adapt.md)
- **Selection** · [Quality presets](predictor-quality.md) · [Search](tuning.md) · [Stacking](stack.md) · [Holdouts](predictor-stages.md)
- **Scoring** · [Value and direction](ranking.md) · [Forecast metrics](metrics.md) · [Custom scores](custom-scores.md) · [Class probabilities](classification-calibration.md)
- **Trading** · [Skill or luck](check-strategy.md) · [Honest prices](check-chances.md) · [Price risk](price-risk.md) · [Chance to end above a price](level-chance.md) · [Prices that move together](prices-together.md) · [Option chains](option-chains.md) · [Order books](order-books.md) · [Exchange calendars](trading-calendar.md) · [Figures as first published](published-data.md) · [Delisted stocks](ended-series.md) · [Label trades](trade-labels.md) · [Beat no change](no-change.md) · [Rank stocks](rank-correlation.md) · [Score after costs](after-costs.md) · [Log every trial](trial-log.md)
- **Stock** · [Order plan](order-plan.md) · [New products](new-products.md)
- **Uncertainty** · [Quantile forecasts](predictor-quantiles.md) · [Joint sample paths](paths.md) · [Reconcile hierarchies](hierarchy.md) · [Calibrate a Polars forecast](polars-calibration.md)
- **Cause and effect** · [What an action changed](effects.md) · [Whom to treat](whom-to-treat.md) · [One store or region](test-by-region.md) · [Ad spend](marketing-spend.md)

## Explain, deploy and monitor

- **Diagnostics** · [Trust report](trust-report.md) · [Feature importance](predictor-importance.md) · [Historical SHAP values](historical-shap.md) · [Attention weights](tft.md) · [Detect anomalies](anomalies.md) · [Find groups](groups.md) · [Monitor live forecasts](monitor.md) · [Check for drift](monitoring.md)
- **Production** · [Save a fit](persistence.md) · [Serve predictions](serving.md) · [Use Falak from Claude or ChatGPT](assistant.md) · [ONNX](onnx.md) · [MLflow](mlflow.md) · [Online updates](online.md)
- **Live forecasts** · [Adapt ensemble weights](live-predictor.md) · [Ranges that correct themselves](ranges-that-adapt.md) · [Try a new model beside the old one](model-trial.md) · [Forecast when an input is missing](missing-inputs.md) · [Log manual changes](adjustments.md)
- **Distributed data** · [Build features on workers](distributed-frame.md) · [Backtest](distributed-frame-cv.md) · [Tune](distributed-frame-tuning.md) · [Predict](distributed-prediction.md)
- **Scale** · [Speed, memory and GPUs](speed-and-memory.md) · [Polars](polars-run.md) · [Distributed tuning and checkpoints](distributed-fit.md) · [Train from a database](neural-store.md) · [Dask](forecast-pooled.md) · [Ray](ray-pooled.md) · [Spark](spark-pooled.md)

## Audit an evaluation

- **Data and splitting** · [Schema and units](schema.md) · [Walk-forward example](validation.md#quickstart) · [Canaries, purging and lockboxes](api/validation.md#splits-leakage-checks-and-holdouts)
- **Reliability** · [Calibration](api/validation.md#probability-calibration-and-blending) · [Conformal prediction](api/validation.md#conformal-prediction-and-interval-coverage) · [Effective sample size, Deflated Sharpe and backtest overfitting](api/validation.md#statistical-diagnostics-and-error-measures)
- **Reports** · [Compare experiment records](experiments.md) · [Generate model cards](api/validation.md#monitoring-reporting-and-model-cards)

## Reproduce results

| Experiment | What it measures |
| --- | --- |
| [M4 ensemble comparison](m4-quantiles.md#use-all-quantiles-as-inputs) | How changing the blend affects errors, direction, interval width and coverage on identical inputs |
| [Matched ridge forecasts](compare-global.md) | Whether multiple implementations agree when the inputs and estimator match |
| [Polars benchmark](polars-benchmark.md) | Wall time and CPU time for building training features |
| [Forecasts against AutoGluon](forecast-benchmark.md) | Error and Elo of `Predictor` and AutoGluon TimeSeries in 43 public tasks |
| [Tables against AutoGluon](tables-benchmark.md) | Error, time and size of `TablePredictor` and AutoGluon Tabular on 24 public tables |

[All guides by title](guides.md) · [Release checks](operations.md) · [Contributing](../CONTRIBUTING.md) · [Changelog](../CHANGELOG.md)
