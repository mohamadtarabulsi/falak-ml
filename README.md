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

It asks nothing. It answers the likeliest question right away. For a list like
this one it tries every column, trains the three likeliest ones fully and shows
how good each answer is:

```text
left: right in 75% of rows, a simple guess (no) in 66%.
  Filled in 60 blank cells: left/predictions.csv
plan: right in 98% of rows, a simple guess (basic) in 47%.
  Check first: bill does nearly all of the work. Leave it out if you don't know it yet when you predict plan (log loss 0.9944 without it, 0.03778 with it, with quick models).
bill: off by 1.61 on average, a simple guess (19.6) by 7.1.
  Check first: plan does nearly all of the work. Leave it out if you don't know it yet when you predict bill (RMSE 8.995 without it, 1.975 with it, with quick models).

Every other column, after a quick look:
  calls: off by 0.979 on average, a simple guess by 1.26
  tenure: off by 14.1 on average, a simple guess by 14.8

Left out as answers:
  customer_id counts the rows
```

These 900 made-up customers took 17 seconds. A larger table stops after about 5
minutes unless you allow more. It cleans, trains, tests, explains and saves each
model in a folder, with the reason for every decision. Then it lists what else
the file can answer, such as when a customer will leave or which ones are alike.
Later, `falak-ml model.falak` predicts new rows with that model or checks if it
still holds. [See what it
recognizes](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/start.md).

Or say what you want to know, in your own words:

```sh
falak-ml churn.csv "who will leave?"
```

A small language model on your computer reads the question and picks the column.
If it isn't sure, a terminal shows you its three best guesses first. On 256
questions about public tables that it had never seen, it picked the right column
or asked in 97%. [See how to
ask](https://mohamadtarabulsi.github.io/falak-ml/your-words/).

Install it with Python 3.11 or later:

```sh
python -m pip install "falak-ml[forecast,excel,words]"
```

New to Python? [Follow the steps for Windows, macOS or
Linux](https://mohamadtarabulsi.github.io/falak-ml/install/).

## Your first forecast

```sh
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
| Which column answers my question? | `falak-ml yourfile.csv "who will leave?"` | [Ask in your own words](https://mohamadtarabulsi.github.io/falak-ml/your-words/) |
| Can I set everything myself? | `falak-ml advanced` | [Advanced mode](https://mohamadtarabulsi.github.io/falak-ml/advanced/) |
| How much should I order today? | `falak-ml order-plan` | [Plan orders](https://mohamadtarabulsi.github.io/falak-ml/order-plan/) |
| What can this table predict at all? | `falak-ml explore` | [Try every column](https://mohamadtarabulsi.github.io/falak-ml/every-column/) |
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

We ran Falak ML against the libraries people use today, on ordinary computers
without a graphics card. In plain words:

- **Its forecasts were the most accurate in 40 of 43 public tests** against
  AutoGluon, Amazon's library for the same job. Its error was 15% lower on
  average than that of AutoGluon's better setting.
- **Its table predictions beat all three AutoGluon settings on 22 of 23 public
  tables.** Each learned one column and filled it in for rows it had never seen.
- **It learns from 100,000 products in 43 seconds.** MLForecast is about as fast
  but needs twice the memory. Darts takes five times as long.
- **Its ranges mean what they say.** A 90% range should hold nine of ten later
  values. Falak's held 88.9% across 28 public datasets, fixed ranges 80.3%.
- **It works out what your file is for.** For 58 tables it had no rule for, it
  put the question an expert would ask first on 52. Which column you want
  predicted is harder to guess, so it [tries every
  column](https://mohamadtarabulsi.github.io/falak-ml/every-column/). On 70 other
  public tables, the one its owner meant was among the three it trained fully on
  51, and 68 of the reports had a score for it.

### Forecasts

| 43 public tests | Elo | Most accurate in |
| --- | ---: | ---: |
| **Falak ML** `best` | **1,315** | **40** |
| AutoGluon `best_quality` | 883 | 2 |
| AutoGluon `high_quality` | 803 | 1 |

Elo is the rating chess players have. A gap of 400 points means ten tests won
for each one lost. Most of the lead comes from Chronos-3, a newer pretrained
model than the one AutoGluon uses. AutoGluon's `extreme` preset needs a graphics
card and wasn't tested. This was version 0.7.0. [See every test, and the three
that Falak lost](https://mohamadtarabulsi.github.io/falak-ml/forecast-benchmark/).

### Tables

| 24 public tables, two minutes each | Elo | Most accurate on |
| --- | ---: | ---: |
| **Falak ML** `best` | **1,445** | **21** |
| Falak ML `balanced` | 954 | 2 |
| AutoGluon `medium` | 912 | 0 |
| AutoGluon `best` | 891 | 0 |
| AutoGluon `high` | 797 | 1 |

AutoGluon didn't finish one table, so that one isn't counted as a win. Seven
leads are about 1% or less, and we improved Falak on half of these tables, so
expect smaller gains on yours. `balanced` predicts 12,900 rows a second and
AutoGluon's `medium` 7,600, but `best` is slower than both. [Look at each
table](https://mohamadtarabulsi.github.io/falak-ml/tables-benchmark/).

### Speed and memory

| Train one model on 100,000 products | Time | Memory |
| --- | ---: | ---: |
| Falak ML | 43 s | **2.4 GB** |
| MLForecast | 48 s | 5.2 GB |
| Darts | 213 s | 3.7 GB |

The products are made up, so anyone can repeat it. Times within a third of each
other are a tie. On a few hundred products MLForecast needs about 1 second where
Falak needs 2. [See how we measured, and where Falak is slower](https://mohamadtarabulsi.github.io/falak-ml/speed-and-memory/).

## Ask Claude or ChatGPT to run it

`falak-ml serve` lets Claude Desktop, Claude Code or the ChatGPT desktop app use
Falak on your computer. Ask "what will Airport sell next week?" or "did the
coupon work?" and it runs the analysis on your file. [Connect it](https://mohamadtarabulsi.github.io/falak-ml/assistant/).

## For people who build models

- **No answers from the future.** Falak trains on what was known at each date,
  and [warns about columns that give the answer away](https://mohamadtarabulsi.github.io/falak-ml/input-leaks/).
- **Many series.** Work in pandas or [Polars](https://mohamadtarabulsi.github.io/falak-ml/polars-run/), on
  [several GPUs](https://mohamadtarabulsi.github.io/falak-ml/neural-panel/) or on [Dask, Ray and Spark](https://mohamadtarabulsi.github.io/falak-ml/forecast-pooled/).
- **Moving over?** Look up the Falak name of each function of
  [Darts](https://mohamadtarabulsi.github.io/falak-ml/from-darts/), [MLForecast](https://mohamadtarabulsi.github.io/falak-ml/from-mlforecast/) and
  [AutoGluon](https://mohamadtarabulsi.github.io/falak-ml/from-autogluon/).
- **Your setup.** Windows, macOS and Linux, Python 3.11 or later, and pandas 2
  or 3.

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
