<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mohamadtarabulsi/falak-ml/main/docs/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/mohamadtarabulsi/falak-ml/main/docs/logo.svg" alt="" width="96">
  </picture>
</p>

<h1 align="center">Falak ML</h1>

<p align="center"><b>Put in your data and get a finished machine learning model, tested and explained</b></p>

<p align="center">
  <a href="https://github.com/mohamadtarabulsi/falak-ml/actions/workflows/checks.yml"><img src="https://github.com/mohamadtarabulsi/falak-ml/actions/workflows/checks.yml/badge.svg?branch=main" alt="Checks"></a>
  <a href="https://pypi.org/project/falak-ml/"><img src="https://img.shields.io/pypi/v/falak-ml" alt="PyPI"></a>
  <a href="https://github.com/mohamadtarabulsi/falak-ml/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Sustainable%20Use-287745" alt="Sustainable Use License"></a>
</p>

<p align="center">
  <a href="https://mohamadtarabulsi.github.io/falak-ml/install/">Install</a> ·
  <a href="#put-in-your-data">Put in your data</a> ·
  <a href="#what-it-does">What it does</a> ·
  <a href="#results">Results</a> ·
  <a href="https://mohamadtarabulsi.github.io/falak-ml/">Guides</a>
</p>

Falak ML is an end-to-end machine learning platform in Python, for time series
forecasting and automated machine learning (AutoML) on tables. It takes your
data from the raw file to a model in daily use:

1. **Data.** It finds the columns, repairs what it can and lists every change.
2. **Checks.** It looks for columns that give the answer away.
3. **Models.** It trains many kinds and mixes the ones that did best.
4. **Tests.** It scores them on dates and rows they never saw, beside a simple
   guess, and tells you how far off they were.
5. **Reasons.** It explains the result in plain words.
6. **Daily use.** It saves the model, learns from new data and warns you when
   that data stops looking like the old.

A beginner can leave every choice to it. A team can make each choice itself,
check every step and repeat a run later with the same result.

## Put in your data

One command takes any ordinary table, from sales by day to a list of customers:

```sh
falak-ml churn.csv
```

```text
churn.csv: 900 rows and 5 columns.

What do you want to know?
  1  What belongs in the 60 blank cells of left?
  2  When will it happen? left says if it did and tenure the time
  3  Which rows are alike?
  4  Which rows are unusual?
  5  Did a discount, campaign or treatment change something?
  6  Can the other columns predict one of them?
  7  Is a model that I already have right about these rows?
  8  Something else. Describe it and get the command or guide

Type a number, or press Enter for 1:
```

Press Enter and it does the rest: it cleans, trains, tests, explains and saves
the model in a new folder, with the reason for every decision. Later,
`falak-ml model.falak` predicts new rows with that model or checks if it still
holds. [See what it recognizes](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/start.md).
This command comes to PyPI with version 0.7.1. Until then, install the newest
code with Python 3.11 or later and Git:

```sh
python -m pip install "falak-ml[forecast,excel] @ git+https://github.com/mohamadtarabulsi/falak-ml.git"
```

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
| Is my trading strategy skill or luck? | `falak-ml check-strategy` | [Check a strategy](https://mohamadtarabulsi.github.io/falak-ml/check-strategy/) |
| Are these prices, scores or chances honest? | `falak-ml check-chances` | [Check stated chances](https://mohamadtarabulsi.github.io/falak-ml/check-chances/) |
| How much could I lose with this price? | `falak-ml price-risk` | [Measure the risk of a price](https://mohamadtarabulsi.github.io/falak-ml/price-risk/) |
| Will this price end above a level? | `falak-ml level-chance` | [Chance to end above a price](https://mohamadtarabulsi.github.io/falak-ml/level-chance/) |
| Which prices move together, and which pairs belong together? | `falak-ml together` | [Compare prices](https://mohamadtarabulsi.github.io/falak-ml/prices-together/) |
| What do these option prices expect? | `falak-ml options` | [Read an option chain](https://mohamadtarabulsi.github.io/falak-ml/option-chains/) |
| Does this order book tell where the price goes next? | `falak-ml order-book` | [Test an order book](https://mohamadtarabulsi.github.io/falak-ml/order-books/) |
| Which days or customers are far from usual? | `falak-ml unusual` | [Find unusual days and rows](https://mohamadtarabulsi.github.io/falak-ml/unusual/) |
| Is this file clean? | `falak-ml clean` | [Repair it and list every change](https://mohamadtarabulsi.github.io/falak-ml/cleaning/) |
| What does my saved model say about new rows? | `falak-ml use` | [Open a saved model](https://mohamadtarabulsi.github.io/falak-ml/saved-models/) |
| Can it do something else? | `falak-ml find` | Describe it and get the command or guide |

They share the same checks of the data, the same tests on later dates and the
same way to save a model. Each one has a list of methods to pick from and takes
[your own algorithm](https://mohamadtarabulsi.github.io/falak-ml/build-your-own-algorithm/), too.

## Everything in it

| Part | What you get |
| --- | --- |
| **Your data** | CSV, Excel, pandas and Polars. [Cleaning](https://mohamadtarabulsi.github.io/falak-ml/cleaning/) with a list of every change, [gaps](https://mohamadtarabulsi.github.io/falak-ml/calendar-gaps/), [days when a product was sold out](https://mohamadtarabulsi.github.io/falak-ml/out-of-stock/) and columns that [give the answer away](https://mohamadtarabulsi.github.io/falak-ml/input-leaks/) |
| **Forecasts** | [92 models](https://mohamadtarabulsi.github.io/falak-ml/forecast-catalog/) from a seasonal average to pretrained networks. [Holidays and promotions](https://mohamadtarabulsi.github.io/falak-ml/events/), [products with no sales yet](https://mohamadtarabulsi.github.io/falak-ml/new-products/), [rare demand](https://mohamadtarabulsi.github.io/falak-ml/hurdle/), [categories](https://mohamadtarabulsi.github.io/falak-ml/classification/) and [shops that add up to the total](https://mohamadtarabulsi.github.io/falak-ml/reconciliation/) |
| **Uncertainty** | Ranges that [correct themselves](https://mohamadtarabulsi.github.io/falak-ml/live-predictor/) and [simulated futures](https://mohamadtarabulsi.github.io/falak-ml/paths/), such as total demand over a week |
| **Reasons** | [Every decision with its reason](https://mohamadtarabulsi.github.io/falak-ml/start/#see-why-it-chose-what-it-chose), [a trust report](https://mohamadtarabulsi.github.io/falak-ml/trust-report/), [what-if questions](https://mohamadtarabulsi.github.io/falak-ml/what-if/), [why a forecast changed](https://mohamadtarabulsi.github.io/falak-ml/why-it-changed/) and [an Excel workbook](https://mohamadtarabulsi.github.io/falak-ml/excel-report/) for others |
| **Tables** | Numbers, categories, [long texts, photos and documents](https://mohamadtarabulsi.github.io/falak-ml/photos-and-documents/), with [boosted trees and pretrained table models](https://mohamadtarabulsi.github.io/falak-ml/tables/) mixed for you |
| **Decisions** | [Tests by region](https://mohamadtarabulsi.github.io/falak-ml/test-by-region/), [ad spend](https://mohamadtarabulsi.github.io/falak-ml/marketing-spend/), [whom to offer a coupon](https://mohamadtarabulsi.github.io/falak-ml/whom-to-treat/) and [how much to order](https://mohamadtarabulsi.github.io/falak-ml/order-plan/) |
| **Every day** | [A backup](https://mohamadtarabulsi.github.io/falak-ml/missing-inputs/) when an input is late, [a log of changes by hand](https://mohamadtarabulsi.github.io/falak-ml/adjustments/), [unusual values](https://mohamadtarabulsi.github.io/falak-ml/anomalies/) and [warnings when the data drifts](https://mohamadtarabulsi.github.io/falak-ml/monitoring/) |
| **Audits** | [Tests on later dates](https://mohamadtarabulsi.github.io/falak-ml/validation/), [leak scans](https://mohamadtarabulsi.github.io/falak-ml/leakage/) and records that [others can repeat](https://mohamadtarabulsi.github.io/falak-ml/experiments/), also for models built elsewhere |
| **Trading, if you need it** | [Skill or luck](https://mohamadtarabulsi.github.io/falak-ml/check-strategy/) for stocks, crypto, futures, options and prediction markets, [losses on bad days](https://mohamadtarabulsi.github.io/falak-ml/price-risk/), [pairs](https://mohamadtarabulsi.github.io/falak-ml/prices-together/), [option chains](https://mohamadtarabulsi.github.io/falak-ml/option-chains/), [order books](https://mohamadtarabulsi.github.io/falak-ml/order-books/), [exchange calendars](https://mohamadtarabulsi.github.io/falak-ml/trading-calendar/), [figures as they were first published](https://mohamadtarabulsi.github.io/falak-ml/published-data/), [scores after costs](https://mohamadtarabulsi.github.io/falak-ml/after-costs/) and [a count of everything you tried](https://mohamadtarabulsi.github.io/falak-ml/trial-log/) |

There are more than 350 [guides](https://mohamadtarabulsi.github.io/falak-ml/guides/).

## Results

| Forecasts in 43 public tasks | Elo | Lowest error |
| --- | ---: | ---: |
| **Falak ML** `best` | **1,315** | **40** |
| AutoGluon `best_quality` | 883 | 2 |
| AutoGluon `high_quality` | 803 | 1 |

A gap of 400 Elo points means ten tasks won for each one lost. The average
error was 15% lower than that of the better AutoGluon preset. Most of the lead
comes from Chronos-3, a newer pretrained model than the one AutoGluon uses.
AutoGluon's `extreme` preset needs a graphics card and wasn't tested. [See every
dataset, and the three that Falak
lost](https://mohamadtarabulsi.github.io/falak-ml/forecast-benchmark/).

| Train one model on 100,000 products | Time | Memory |
| --- | ---: | ---: |
| Falak ML | 43 s | **2.4 GB** |
| MLForecast | 48 s | 5.2 GB |
| Darts | 213 s | 3.7 GB |

Times within a third of each other are a tie. On a few hundred products
MLForecast needs about 1 second where Falak needs 2. [See how we measured, and
where Falak is slower](https://mohamadtarabulsi.github.io/falak-ml/speed-and-memory/).

- **Tables.** With two minutes for each of 24 public tables and no graphics
  card, the `best` setting had a lower error than AutoGluon's on 22 of the 23
  that both finished, seven of them by about 1% or less. AutoGluon didn't finish
  the other one. We improved Falak on half of these tables, so
  [look at each one](https://mohamadtarabulsi.github.io/falak-ml/tables-benchmark/).
- **Ranges.** On 28 public datasets, 90% ranges that correct themselves held
  88.9% of the later values. Fixed ranges held 80.3%.

## Ask Claude or ChatGPT to run it

`falak-ml serve` lets Claude Desktop, Claude Code or the ChatGPT desktop app use
Falak on your computer. Ask "what will Airport sell next week?" or "did the
coupon work?" and it runs the analysis on your file. [Connect it](https://mohamadtarabulsi.github.io/falak-ml/assistant/).

## For people who build models

- **No answers from the future.** Falak trains on what was known at each date,
  and [warns about columns that give the answer away](https://mohamadtarabulsi.github.io/falak-ml/input-leaks/).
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
