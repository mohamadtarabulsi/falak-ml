# Falak ML

[![Checks](https://github.com/mohamadtarabulsi/falak-ml/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/mohamadtarabulsi/falak-ml/actions/workflows/checks.yml)
[![PyPI](https://img.shields.io/pypi/v/falak-ml)](https://pypi.org/project/falak-ml/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://github.com/mohamadtarabulsi/falak-ml/blob/main/pyproject.toml)
[![Sustainable Use License](https://img.shields.io/badge/license-Sustainable%20Use-287745)](https://github.com/mohamadtarabulsi/falak-ml/blob/main/LICENSE)

**Train, compare and update time series forecasts in Python.** Falak ML
checks what was known at each forecast date, so late labels and future
features don't slip into a backtest. Compare models on value and direction,
combine their predictions and measure how often the actual values fall
inside your intervals.

[Installation](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/install.md) · [Quickstart](#forecast-a-week-of-sales) · [Capabilities](#what-can-falak-do) · [Results](#results-on-773-time-series) · [Model catalog](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/forecast-catalog.md) · [Documentation](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/README.md) · [Changelog](https://github.com/mohamadtarabulsi/falak-ml/blob/main/CHANGELOG.md)

## Leakage demo

**Is a one-day gap enough?** A restaurant predicts meals a week at a time.
The final counts take one to five days to arrive. A fixed one-row gap lets
the model train on counts it would still be waiting for.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mohamadtarabulsi/falak-ml/blob/main/examples/leakage.ipynb)
[Preview the scikit-learn notebook](https://github.com/mohamadtarabulsi/falak-ml/blob/main/examples/leakage.ipynb) · [Scan a CSV](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/quickstart.md#scan-your-own-csv) · [Train a model](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/quickstart.md#train-from-csv)

| Training cutoff | Unavailable labels across the same 42 test days |
| --- | ---: |
| `TimeSeriesSplit(gap=1)` | 12 |
| Falak walk-forward using each label's arrival time | 0 |

Try the notebook on this synthetic example, then replace the meal counts
with your own data. The last step fits a scikit-learn pipeline on each fold.

<details>
<summary>Run four planted leaks locally and inspect the model card</summary>

Use Python 3.11 or later. Install the package from PyPI and clone the
repository for the [demo script](https://github.com/mohamadtarabulsi/falak-ml/blob/main/examples/planted_leak_demo.py) and
sample CSV files. Choose a new output directory for each run.

```sh
python -m pip install falak-ml
git clone --depth 1 https://github.com/mohamadtarabulsi/falak-ml.git
cd falak-ml
python examples/planted_leak_demo.py --output demo-run
```

The demo uses a synthetic random walk with a fixed seed.

```text
Availability guard caught tomorrow's return (0.01288)
Purge and embargo caught 8 overlapping labels and 2 rows inside the embargo in fold 2
Constant predictor passed 3 shuffles.
Shuffled-label canary caught a target join. Shuffled iid labels beat AUC, Brier limits at seed 8
Lockbox caught reuse of 29 reserved dates
Model card written to demo-run/card.md
```

The planted target join gives the predictor a perfect hit rate and a Brier
score of zero on **205 held-out rows**. It also predicts shuffled labels, so
the model card rejects it. These four purged folds allow training on either
side of each test window. The [CSV trainer](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/quickstart.md#train-from-csv) uses past rows only.

Open `demo-run/card.md` to see the checks from `manifest.json` and the fold
scores from `walk_forward_report.json`. You can also render the run as HTML.

```sh
python -m falak_ml.modelcard demo-run demo-run/card.html
```

</details>

## Forecast a week of sales

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mohamadtarabulsi/falak-ml/blob/main/examples/forecast.ipynb)
[Preview the notebook](https://github.com/mohamadtarabulsi/falak-ml/blob/main/examples/forecast.ipynb) · [Run from the command line](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/quickstart.md#compare-daily-forecasts)

**Have a spreadsheet?** `falak-ml auto sales.csv --horizon "1 week"` finds the
columns, compares models on past dates and explains the forecast.
[Start here](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/auto.md).

Install it from [PyPI](https://pypi.org/project/falak-ml/) with
Python 3.11 or later.

```sh
python -m pip install "falak-ml[forecast]"
curl --no-clobber -fsSLO https://raw.githubusercontent.com/mohamadtarabulsi/falak-ml/main/examples/daily.csv
```

[`daily.csv`](https://github.com/mohamadtarabulsi/falak-ml/blob/main/examples/daily.csv) has 91 days of synthetic sales for
two stores. Falak learns the blend on three weeks of forecasts and
scores it on the next two. Each forecast covers seven days.

```python
from falak_ml import forecast

predictor = forecast.Predictor(horizon=7, freq="D").fit(
    "daily.csv", windows=(3, 2)
)
scores = predictor.leaderboard()
print(scores[["model", "n", "mae", "n_misses"]].round(2).to_string(index=False))

future = predictor.predict()
print(future.groupby("unique_id")["prediction"].sum().round(1))
```

| Model | Forecasts | Mean absolute error (units) | Wrong directions |
| --- | ---: | ---: | ---: |
| Ensemble | 28 | **3.17** | **0** |
| Extra trees | 28 | 3.45 | 1 |
| Ridge | 28 | 3.35 | 2 |

The blend predicts **534.2 units for east** and **814.9 for west** next
week. A direction miss means the forecast and the observation disagree
on up, flat or down relative to the last known value. The
[default ranking](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/ranking.md) accounts for both value and direction.

![Daily sales and forecasts for two stores. The shaded week shows the next seven predictions.](https://raw.githubusercontent.com/mohamadtarabulsi/falak-ml/main/docs/sales-forecast.png)

Use a CSV or pandas DataFrame with `unique_id` (series), `ds` (time) and
`y` (value). For [Parquet, Arrow or Polars](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/input.md#parquet-arrow-and-polars),
add the `columnar` extra. [Save and reload the predictor](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/predictor.md)
to reuse the fitted models.

**Do measurements arrive late?** Set `available_at` to the time each value
became available. For the final fit, `Predictor` needs every value strictly
before the next forecast date. If the latest rows are still pending,
[`fit_delayed`](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/forecast-panel.md#save-a-fit-when-recent-labels-are-pending)
can fit, save and update a pooled regression using each series' released
history. You can also [forecast from different end dates](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/staggered.md).

## Results on 773 time series

How much does the way you **combine forecasts** matter? On the public M4
weekly and hourly data, we gave two ensemble methods the same lower,
median and upper forecasts from four models. The target coverage was 80%.

| M4 series | Ensemble | MAE of median forecasts ↓ | Wrong directions ↓ | Coverage | Mean interval width |
| --- | --- | ---: | ---: | ---: | ---: |
| 359 weekly | Falak pooled | **302.25** | **1,466** | 71.89% | 744 |
| 359 weekly | AutoGluon, 256 rounds, sorted | 342.21 | 1,701 | 64.24% | 1,263 |
| 414 hourly | Falak pooled | **352.43** | 1,690 | 80.86% | 1,271 |
| 414 hourly | AutoGluon, 256 rounds, sorted | 526.90 | **1,556** | 79.49% | 5,661 |

Falak's median forecasts had lower mean absolute error in both groups.
They missed 235 fewer directions across 4,667 weekly forecasts and 134
more across 19,872 hourly forecasts. Weekly intervals were too narrow.
Calibration lifted weekly coverage to 78.25% and increased mean width to
879. We reused these test sets during development, so the comparison
applies to these ensemble recipes and data.

[Reproduce the experiment](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/m4-quantiles.md#use-all-quantiles-as-inputs) · [Compare matched ridge forecasts](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/compare-global.md) · [Try other datasets](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/datasets.md)

## What can Falak do?

Use the [forecasting API](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/forecast-api.md) or the [command line](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/quickstart.md).
Start with a seasonal baseline, fit a statistical model, train a tree or
a neural network, or bring a fitted checkpoint. Run `forecast.model_names()`
to list the registered names and check the [model catalog](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/forecast-catalog.md)
for inputs and optional dependencies.

Already have a model? [Score its forecasts](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/evaluation.md) on the dates and
horizons you care about, or [validate a training pipeline](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/validation.md)
with your own features and labels.

| Goal | Start here |
| --- | --- |
| Prepare data and features | [Load a panel](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/forecast-panel.md) · [Write a feature](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/features.md) · [Group lags](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/lag-groups.md) · [Fit transforms inside each fold](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/preprocessing.md) |
| Check for leakage | [Scan a CSV](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/quickstart.md#scan-your-own-csv) · [Set release times](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/forecast-exogenous.md) · [Purge overlaps](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/algorithms.md#which-training-rows-can-stay) · [Reserve a one-use holdout](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/algorithms.md#who-can-evaluate-a-reserved-window) |
| Choose a target | [Forecast values](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/predictor.md) · [Predict direction](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/direction-model.md) · [Predict a category](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/classification.md) · [Calibrate probabilities](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/classification-calibration.md) |
| Train across many series | [Pooled regression](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/global.md) · [Neural networks](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/neural-panel.md) · [Pretrained models](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/pretrained.md) |
| Adapt a model | [Fine-tune a checkpoint](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/refine.md) · [Fine-tune Chronos](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/adapt.md) · [Update as data arrives](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/live-predictor.md) |
| Find a model or blend | [Tune a portfolio](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/predictor-portfolio.md) · [Set a cost for misses](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/ranking.md) · [Reserve a final test period](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/predictor-stages.md) |
| Forecast a range of outcomes | [Quantiles](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/predictor-quantiles.md) · [Joint paths](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/paths.md) · [Reconcile totals](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/hierarchy.md) |
| Explain predictions | [Feature importance](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/predictor-importance.md) · [SHAP over time](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/historical-shap.md) · [Neural explanations](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/neural-shap.md) · [Attention weights](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/tft.md) |
| Investigate errors | [Residual diagnostics](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/residual-diagnostics.md) · [Anomaly detection](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/anomalies.md) · [Monitor live forecasts](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/monitor.md) · [Detect drift](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/monitoring.md) |
| Scale up | [Polars](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/polars-run.md) · [Train from a database](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/neural-store.md) · [Dask](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/forecast-pooled.md) · [Ray](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/ray-pooled.md) · [Spark](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/spark-pooled.md) |
| Audit a result | [Compare runs](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/experiments.md) · [Check for selection bias](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/api/validation.md#statistical-diagnostics-and-error-measures) · [Generate a model card](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/api/validation.md#monitoring-reporting-and-model-cards) |
| Deploy a forecast | [Serve a regression](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/serving.md) · [Export to ONNX](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/onnx.md) · [Track runs with MLflow](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/mlflow.md) |

[Forecasting API](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/forecast-api.md) · [Validation API](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/api/validation.md) · [All guides](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/guides.md) · [Migrating to Falak](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/migration.md) · [Supported workflows and limitations](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/gaps.md)

## License

Falak ML is free to use, at home or inside your company, under the
[Sustainable Use License](https://github.com/mohamadtarabulsi/falak-ml/blob/main/LICENSE). You can read, change and share the code.
You can't sell it or offer it to customers as a paid product or service without
an agreement with Falak, Inc. Code adapted from other projects keeps its
[original license](https://github.com/mohamadtarabulsi/falak-ml/blob/main/THIRD_PARTY_NOTICES.md).

## Methods and references

| Method | Reference |
| --- | --- |
| Walk-forward splits, purging, embargo and one-look holdouts | [Worked examples](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/validation.md#quickstart) · [Algorithms](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/algorithms.md) |
| Deflated Sharpe ratio and probability of backtest overfitting | [Statistical checks](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/api/validation.md#statistical-diagnostics-and-error-measures) · [Heavy-tail variance floor](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/algorithms.md#deflated-sharpe-variance-floor) |
| Adaptive conformal inference | [Gibbs and Candès](https://arxiv.org/abs/2106.00170). Optional proportional and derivative terms draw on Angelopoulos, Candès and Tibshirani, [Conformal PID Control for Time Series Prediction](https://proceedings.neurips.cc/paper_files/paper/2023/hash/47f2fad8c1111d07f83c91be7870f8db-Abstract-Conference.html) (NeurIPS 2023). |

[Full method index](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/validation.md#methods-and-references) · [Contributing](https://github.com/mohamadtarabulsi/falak-ml/blob/main/CONTRIBUTING.md) · [Changelog](https://github.com/mohamadtarabulsi/falak-ml/blob/main/CHANGELOG.md) · [License](https://github.com/mohamadtarabulsi/falak-ml/blob/main/LICENSE) · [Third-party notices](https://github.com/mohamadtarabulsi/falak-ml/blob/main/THIRD_PARTY_NOTICES.md)
