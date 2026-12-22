<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mohamadtarabulsi/falak-ml/main/docs/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/mohamadtarabulsi/falak-ml/main/docs/logo.svg" alt="" width="96">
  </picture>
</p>

<h1 align="center">Falak ML</h1>

<p align="center"><b>Forecasts and predictions from your own table, tested on dates the model never saw</b></p>

<p align="center">
  <a href="https://github.com/mohamadtarabulsi/falak-ml/actions/workflows/checks.yml"><img src="https://github.com/mohamadtarabulsi/falak-ml/actions/workflows/checks.yml/badge.svg?branch=main" alt="Checks"></a>
  <a href="https://pypi.org/project/falak-ml/"><img src="https://img.shields.io/pypi/v/falak-ml" alt="PyPI"></a>
  <a href="https://github.com/mohamadtarabulsi/falak-ml/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Sustainable%20Use-287745" alt="Sustainable Use License"></a>
</p>

<p align="center">
  <a href="https://mohamadtarabulsi.github.io/falak-ml/install/">Install</a> ·
  <a href="#your-first-forecast">First forecast</a> ·
  <a href="#what-it-does">What it does</a> ·
  <a href="#results">Results</a> ·
  <a href="https://mohamadtarabulsi.github.io/falak-ml/">Guides</a>
</p>

Give Falak a spreadsheet of sales, visits or prices. It finds the columns,
repairs what it can and lists every change. It tests many models on past dates,
mixes the best ones and tells you how far off they were. Leave every choice to
it, or make each one yourself.

## Your first forecast

You need Python 3.11 or later. New to Python?
[Follow the steps for Windows, macOS or Linux](https://mohamadtarabulsi.github.io/falak-ml/install/).

```sh
python -m pip install "falak-ml[forecast,excel]"
falak-ml can-predict sales.csv --horizon "2 weeks"
falak-ml auto sales.csv --horizon "2 weeks"
```

`can-predict` says within seconds whether the file can be forecast and how long
the training takes. `auto` writes a folder with the forecast, a chart and a
report in plain words. No file at hand? Take [91 days of made-up
sales](https://github.com/mohamadtarabulsi/falak-ml/blob/main/examples/daily.csv).

The same in Python:

```python
from falak_ml import forecast

result = forecast.auto("sales.csv", "2 weeks")
print(result)
```

![Daily sales and forecasts for two stores](https://raw.githubusercontent.com/mohamadtarabulsi/falak-ml/main/docs/sales-forecast.png)

## What it does

| You ask | Command | Guide |
| --- | --- | --- |
| What will we sell next week? | `falak-ml auto` | [Forecast a spreadsheet](https://mohamadtarabulsi.github.io/falak-ml/auto/) |
| Can I set everything myself? | `falak-ml advanced` | [Advanced mode](https://mohamadtarabulsi.github.io/falak-ml/advanced/) |
| How much should I order today? | `falak-ml order-plan` | [Plan orders](https://mohamadtarabulsi.github.io/falak-ml/order-plan/) |
| What belongs in the blank cells of this column? | `falak-ml table` | [Predict a column](https://mohamadtarabulsi.github.io/falak-ml/tables/), also from [photos and documents](https://mohamadtarabulsi.github.io/falak-ml/photos-and-documents/) |
| When will this customer leave or this machine fail? | `falak-ml time-to-event` | [Time until an event](https://mohamadtarabulsi.github.io/falak-ml/survival/) |
| Did the discount raise sales? | `falak-ml effect` | [Cause and effect](https://mohamadtarabulsi.github.io/falak-ml/effects/) |
| Which customers are alike? | `falak-ml groups` | [Find groups](https://mohamadtarabulsi.github.io/falak-ml/groups/) |
| What should each customer see next? | `falak-ml recommend` | [Recommendations](https://mohamadtarabulsi.github.io/falak-ml/recommend/) |
| Were our old forecasts any good? | `falak-ml check-forecasts` | [Check past forecasts](https://mohamadtarabulsi.github.io/falak-ml/check-forecasts/) |
| Can I trust the model I already have? | `falak-ml check-model` | [Check a model](https://mohamadtarabulsi.github.io/falak-ml/check-a-model/) |
| Should the new model replace the live one? | `falak-ml model-trial` | [Run a fair trial](https://mohamadtarabulsi.github.io/falak-ml/model-trial/) |

They share the same checks of the data, the same tests on later dates and the
same way to save a model. Each one has a list of methods to pick from and takes
[your own algorithm](https://mohamadtarabulsi.github.io/falak-ml/build-your-own-algorithm/), too.

## Results

Measured on a computer with 4 processors:

| Train one model on 100,000 products | Time | Memory |
| --- | ---: | ---: |
| Falak ML | 43 s | **2.4 GB** |
| MLForecast | 48 s | 5.2 GB |
| Darts | 213 s | 3.7 GB |

Times within a third of each other are a tie. On a few hundred products
MLForecast needs about 1 second where Falak needs 2. [See how we measured, and
where Falak is slower](https://mohamadtarabulsi.github.io/falak-ml/speed-and-memory/).

- **Tables.** With two minutes for each of 24 public tables and no graphics
  card, the `best` setting had a lower error than AutoGluon's on 23, seven of
  them by about 1% or less. We improved Falak on half of these tables, so
  [look at each one](https://mohamadtarabulsi.github.io/falak-ml/tables-benchmark/).
- **Ranges.** On 28 public datasets, 90% ranges that correct themselves held
  88.9% of the later values. Fixed ranges held 80.3%.
- **Forecast accuracy.** A test against the best settings of AutoGluon on 43
  public datasets comes next. Its result will stand here, also where Falak
  loses.

## Ask Claude or ChatGPT to run it

`falak-ml serve` lets Claude Desktop, Claude Code or the ChatGPT desktop app use
Falak on your computer. Ask "what will Airport sell next week?" and it runs the
forecast on your file. [Connect it](https://mohamadtarabulsi.github.io/falak-ml/assistant/).

## For people who build models

- **No answers from the future.** Falak trains on what was known at each date,
  and [warns about columns that give the answer away](https://mohamadtarabulsi.github.io/falak-ml/input-leaks/).
- **92 forecasting models** from a seasonal average to pretrained networks, in
  [one catalog](https://mohamadtarabulsi.github.io/falak-ml/forecast-catalog/).
- **Ranges that hold what they promise.** They
  [correct themselves](https://mohamadtarabulsi.github.io/falak-ml/live-predictor/) as new results come in.
- **Many series.** Work in pandas or [Polars](https://mohamadtarabulsi.github.io/falak-ml/polars-run/), on
  [several GPUs](https://mohamadtarabulsi.github.io/falak-ml/neural-panel/) or on [Dask, Ray and Spark](https://mohamadtarabulsi.github.io/falak-ml/forecast-pooled/).
- **Moving over?** [Find each function of Darts, MLForecast and
  AutoGluon](https://mohamadtarabulsi.github.io/falak-ml/migration/) and its name in Falak.

## Roadmap

1. An assistant that answers questions about your forecasts in plain words, with
   the language model of your choice
2. Recorded speech as a column of a table
3. Prices and stock orders that improve by trial and error
4. A short video or picture that explains a forecast

Something missing? [Open an issue](https://github.com/mohamadtarabulsi/falak-ml/issues).

## License

Falak ML is free to use, at home or inside your company, under the
[Sustainable Use License](https://github.com/mohamadtarabulsi/falak-ml/blob/main/LICENSE).
You can read, change and share the code. You can't sell it or offer it to
customers as a paid product or service without an agreement with Falak, Inc.
Code adapted from other projects keeps its
[original license](https://github.com/mohamadtarabulsi/falak-ml/blob/main/THIRD_PARTY_NOTICES.md).
