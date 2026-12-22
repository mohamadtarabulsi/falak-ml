# Forecast one or many series

A buyer ordering stock every Monday needs seven daily predictions for each
store. The useful test repeats that Monday decision on earlier weeks, using
only the sales and promotions the buyer knew about at the time. The panel
runner handles training, this historical test, and the next order in one run.

## Start with a CSV

With Python 3.11 or later, run the following in the folder that holds the
[examples](install.md#files-that-the-guides-read).

```sh
python -m pip install "falak-ml[forecast]"
falak-ml forecast-panel examples/daily.csv \
  --horizon 7 --windows 10 --report --output week
```

Open `week/report.html` in a browser. It works offline. The sample has
two stores with 91 days of synthetic sales. The first forecast uses
21 days for training. Each new Monday adds another week of history.
The final forecast uses all 91 days.

| File in the new directory | What you can check |
| --- | --- |
| `backtest.csv` | Forecast date, training cutoff, prediction, actual and range for each decision |
| `leaderboard.csv` | Errors and interval coverage by model, sorted by mean absolute error |
| `future.csv` | Next week's point forecasts and ranges for every model and store |
| `manifest.json` | Settings and model names for the run |
| `report.html` | Optional visual summary. The CSV files contain the full results |

Use a new directory for each run. Keep the input snapshot and the package
versions alongside the outputs to reproduce a decision. On the next order
date, append the new observations and run again. Models are refitted at each
origin, including the final one.

Select candidates with `--model ridge --model forest`. The
[model catalog](forecast-catalog.md) lists the available names.

## Replace the sample

Use a UTF-8 CSV or a pandas DataFrame. For [Parquet, Arrow or Polars](input.md#parquet-arrow-and-polars),
install the `columnar` extra. If your file has other column names, typed
dates or missing rows, run it through [`forecast.clean_data`](cleaning.md)
first. Your first few rows might look like this.

```csv
unique_id,ds,y,available_at,promo,known_at
east,2025-01-06,47,2025-01-07T09:00:00Z,0,2024-12-01
west,2025-01-06,90,2025-01-07T09:00:00Z,1,2024-12-01
east,2025-01-07,56,2025-01-08T09:00:00Z,1,2024-12-01
west,2025-01-07,91,2025-01-08T09:00:00Z,0,2024-12-01
```

- Use `ds` for the period start and `y` for the numeric observation.
  Omit `unique_id` for one series. All series need the same complete,
  regular calendar. Resolve gaps and duplicate timestamps before training.
  A missing sale and a confirmed zero have different meanings.
- Specify the actual publication time of each observation in `available_at`.
  By default an observation becomes available one nanosecond before the
  following period. All times are evaluated in UTC. A date alone means
  midnight UTC. If a figure is corrected later, add a second row for the
  same date with the new `y` and its own `available_at`. Each forecast then
  uses the figure that was public at the time, as in
  [this example](published-data.md#sales-that-are-corrected-later).
- Pass `--known promo` to use the planned promotion. Repeat `--known` for
  additional numeric inputs. Give the latest publication time of those
  inputs in `known_at` on each row. Include all future periods through
  the horizon with blank `y` and `available_at` and complete inputs.
  Use the schedule available at the decision date. If an input changes
  before its date, as a weather forecast does, keep
  [one row per version](published-data.md#weather-forecasts-that-change-every-day)
  with its own `known_at`.
- The origin is the first period being forecast. Every label used for
  fitting and every input used for forecasting must be available **strictly
  before** the origin. If Tuesday's sales arrive on Wednesday morning, a
  Wednesday midnight run uses sales through Monday. Models predict Tuesday
  on the way to Wednesday. The output records the skipped period in
  `bridge`. With multiple series, the earliest unreleased observation
  limits training for the whole panel.

Set `--freq h --season 24` for hourly data with daily seasonality, or
`--freq MS --season 12` for month starts with annual seasonality. Horizon,
step, season and maximum history are counts of periods. By default the
distance between origins equals the forecast horizon. Use `--step 1` to
forecast every period, including overlapping horizons. Leave enough
history before the first origin for the longest lag and all training targets.

## Save a fit when recent labels are pending

Use `forecast.fit_delayed` for a reusable regression forecast when stores
report on different schedules. Set `origin` to the first date you want to
forecast. Falak fits through each store's last uninterrupted run of released
sales and reports its gap in `bridge`. For comparison, the standard
`Predictor` requires all training labels to be available at the next period.

```python
import pandas as pd

from falak_ml import forecast

sales = pd.read_csv("examples/daily.csv", parse_dates=["ds"])
sales["available_at"] = sales.ds + pd.Timedelta(12, "h")
sales.loc[sales.unique_id == "west", "available_at"] += pd.Timedelta(1, "D")
orders = forecast.fit_delayed(sales, origin="2025-04-07", horizon=7)
print(orders.releases())
week = orders.predict()
orders.save("orders.falak")

# Sunday's west sales arrive at noon on Monday.
arrivals = sales[(sales.unique_id == "west") & (sales.ds == "2025-04-06")]
restored = forecast.DelayedPredictor.load("orders.falak")
restored.update(arrivals, origin="2025-04-08")
next_week = restored.predict()
```

At Monday midnight, east has 91 usable observations and west has 90. A
release exactly at the origin waits until the next run. Give pending rows
their `available_at` timestamps and leave `y` blank. You can also omit them
if no later row of the same store has arrived. A pending date blocks all
later observations in that series, even if they arrive first.
The saved file contains the fitted regressors and **only released history**.
Keep that data private. For an update, resubmit rows in sequence starting
just after each updated store's `train_end`. A row for an earlier date
corrects it. The method refits at the later origin. Omitted stores retain
their previous observations. To replay earlier issues on the retained data,
use `restored.backtest(windows=3)`.

Use `forecast.regression` or `forecast.lag_regression` to customize the
model. For known inputs such as promotions, fill the dates returned by
`orders.make_future_dataframe()` with those inputs and their `known_at`
timestamps, then call `orders.predict(future=plan)`. Recursive models also
need inputs during each gap. Leave `y` out of the plan and use only
information published before the issue time.

## Compare settings and select a forecast

Fit three ridge penalties with a separate fit per lead. Include a simple
seasonal benchmark. The automatic selector tracks which configuration
has the smallest mean absolute error for each store and lead, using only
errors released before each decision.

```python
from sklearn.linear_model import Ridge

from falak_ml import forecast

models = {"weekly": forecast.seasonal(7)}
for penalty in (0.1, 1.0, 10.0):
    models[f"ridge-{penalty}"] = forecast.regression(
        Ridge(alpha=penalty), strategy="direct"
    )

result = forecast.run(
    "examples/daily.csv", models, horizon=7, windows=10, ensemble=False
)
print(result.leaderboard)
print(forecast.scores(result.backtest, by=["unique_id", "horizon"]))
orders = result.future.query("model == 'auto'")
print(orders[["unique_id", "ds", "selected_model", "prediction"]])
print(forecast.compare(result.backtest, reference="weekly", block_size=2))
```

The first supplied model wins ties and starts each series until errors
arrive. By default, `run` also adds an equal-weight ensemble as a candidate.
Set `select=False` to skip automatic selection. When choosing settings by
hand, reserve a later period to evaluate the final choice. Selecting the
best row of the completed leaderboard and quoting its score on the same
dates can give an optimistic estimate.

Use `forecast.backtest` for historical predictions alone and
`forecast.predict` for a fresh point forecast without a historical run.
Both accept named callables. Each callable gets a copy of the available
history, the grid to predict and a keyword argument `freq`. Fit from
scratch and return one row per requested `unique_id` and `ds` with a
finite numeric `prediction`. The runner aligns rows by key. Keep external
state and full-data feature calculations out of the callable.

## Count wrong directions

Add `--direction` to compare increases, decreases and unchanged values
with the last training value (`reference`). The comparison uses the same
reference at every lead, even when a late label creates a gap before
the origin. A forecast of no change misses an increase or decrease.
Rank by `miss_rate`, then by mean absolute error. `n_misses` counts
mistakes and `direction_accuracy` is the fraction correct.

```sh
falak-ml forecast-panel examples/daily.csv --direction \
  --model seasonal --model ridge --model direction \
  --horizon 1 --windows 28 --report --output moves
```

Each `--model` adds a [named model](forecast-catalog.md) and replaces
the default candidates. With the defaults, `--direction` adds a classifier.
A vote uses the most common direction across candidates. Ties go to
the first candidate with a winning direction. The automatic selector
learns from earlier released errors for each series and lead. Compare
the decisions with [paired uncertainty estimates](forecast-comparison.md).

## Read the results

The leaderboard scores every forecast against the eventual observation.
When windows overlap, the same date can be scored at several leads. Each
forecast receives equal weight. Compare individual stores and horizons to
see where a good overall ranking hides a large miss.

- MAE gives typical absolute error in the units of the target. RMSE
  gives more weight to large misses. Positive bias means overprediction.
- WAPE divides total absolute error by total absolute demand. Multiply
  by 100 to display a percentage. It is undefined when demand is all zero.
- The interval around a prediction uses earlier released absolute errors
  for that model, store and lead. The rank is the ceiling of
  `(n + 1) * level`. For 90% ranges it takes nine errors before the first
  range can be shown. Check `n_intervals`, observed coverage and mean width
  together. On this short example only the last historical week has ranges.
  Changing demand and serial dependence can shift future coverage.
- A [paired comparison](forecast-comparison.md) gives an interval for the
  difference in MAE across models. Ten weekly origins offer little evidence
  about small differences. Use more history for a deployment decision.

Explore [custom features and strategies](regression.md), [regional and
company totals](hierarchy.md) and a [real rental benchmark](forecast-bikes.md).
