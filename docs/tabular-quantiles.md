# Forecast conditional quantiles with tabular models

A shop may order stock against the 90th percentile of demand and plan
staffing around the median. Use `forecast.quantile_regression` to learn
both from sales, past foot traffic and a promotion calendar. Install the
[forecasting extra](install.md#install-from-github) to follow along.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from falak_ml import forecast


def trees(level):
    return GradientBoostingRegressor(
        loss="quantile", alpha=level, n_estimators=20, random_state=7
    )


dates = pd.date_range("2025-01-01", periods=100)
day = np.arange(len(dates))
promo = (day % 10 == 0).astype(int)
noise = np.random.default_rng(7).normal(size=len(dates))
data = pd.DataFrame(
    {
        "ds": dates,
        "y": 30 + 15 * promo + 5 * np.sin(2 * np.pi * day / 7) + noise,
        "promo": promo,
        "traffic": 100 + day + 20 * promo,
        "known_at": dates - pd.Timedelta(7, "D"),
        "available_at": dates + pd.Timedelta(1, "D"),
    }
)
models = {
    strategy: forecast.quantile_regression(
        (0.1, 0.5, 0.9),
        estimator_factory=trees,
        strategy=strategy,
        **({"paths": 1024, "seed": 7} if strategy == "recursive" else {}),
    )
    for strategy in ("direct", "stacked", "recursive")
}
rows = forecast.probabilistic(
    data, models, horizon=[1, 3], windows=4, known=("promo",), past=("traffic",)
)
scores = forecast.distribution_scores(rows, by=("horizon",))
print(scores[["model", "horizon", "quantile", "n", "pinball", "coverage"]])
```

Each window fits fresh models at a historical origin. Compare the same
quantile and lead across models. Lower mean pinball loss is better.
Coverage measures the share of actuals at or below the forecast. Four
outcomes per lead illustrate the API. Use more origins to assess coverage
and reserve later dates for a final comparison.

## Choose a strategy

| Strategy | Fits per quantile at each origin | How it predicts |
| --- | --- | --- |
| `direct` (default) | One per step | Learns a separate distribution for each lead from a fixed history. |
| `stacked` | One | Pools all steps and includes the lead number as a feature. |
| `masked` | One | Trains [`masked_tabular`](masked-tabular.md) at each level, with one randomly drawn lead per past date. |
| `recursive` | One | Learns a one-step distribution and simulates forward, updating each path's lags, rolling features and exponential averages. |

The default estimator is a gradient-boosted tree regressor with pinball
loss. A custom factory takes a probability and returns a cloneable
scikit-learn regressor trained for that quantile. With `masked` some lags
are missing, so the default is `HistGradientBoostingRegressor` and your own
regressor must accept missing features too. Predictions at each step are
sorted to prevent crossing.

Recursive forecasts require two or more levels. The first step from
the last published target uses the fitted quantiles directly. Later steps
summarize simulated values. Each step and series draws independent
probabilities for each path. Values between and beyond the fitted quantiles
follow a normal curve drawn through them, so ranges keep widening as they
should. For a series that was never negative, draws stop at zero. Use a denser
grid with extreme levels when the tails matter. More paths reduce sampling
noise. Defaults are 512 paths per series and seed zero. The sampling model
does not estimate joint shocks across series.

## Try another way to scale each series

Several series can share one model because each is learned as its distance
from its own average, in units of its own spread. You can measure it between
its lowest and highest value instead. On a public set of 60 hourly series
this cut the loss of direct models by a quarter and raised the loss of
recursive ones by as much. On two daily panels it changed little. Add it as
another candidate and compare both on the same dates.

```python
shops = pd.concat(
    [
        data.assign(unique_id="small"),
        data.assign(unique_id="large", y=data["y"] ** 2),
    ]
)[["unique_id", "ds", "y", "available_at"]]
usual = forecast.quantile_regression(estimator_factory=trees)
ranged = forecast.transform(
    forecast.quantile_regression(estimator_factory=trees, scale=False),
    scale="minmax",
)
rows = forecast.probabilistic(
    shops, {"usual": usual, "ranged": ranged}, horizon=3, windows=4
)
print(forecast.distribution_scores(rows)[["model", "quantile", "pinball"]])
```

## Predict many leads for many series

`stacked` trains on one row per date and lead. For 48 hourly leads that is
48 times the history. `masked` trains on one row per date for any number of
leads. Its options are those of
[`masked_tabular`](masked-tabular.md#forecast-series-of-different-sizes).
Combine it with `scale="mean_abs"` when series differ in size. Series may
start on different dates but must end together. `max_samples` limits the training
rows of a long table. This example needs
`python -m pip install "falak-ml[forecast]" "lightgbm>=4.6,<5"`.

```python
from lightgbm import LGBMRegressor

from falak_ml import forecast


def boosted(level):
    return LGBMRegressor(
        objective="quantile", alpha=level, learning_rate=0.05, verbose=-1
    )


model = forecast.transform(
    forecast.quantile_regression(
        (0.1, 0.5, 0.9),
        estimator_factory=boosted,
        strategy="masked",
        lags=(1, 2, 7, 14, 28),
    ),
    scale="mean_abs",
)
rows = forecast.probabilistic(
    "examples/daily.csv", {"masked": model}, horizon=14, windows=4
)
scores = forecast.distribution_scores(rows)
print(scores[["quantile", "n", "pinball", "coverage"]].round(2))
```

```text
   quantile    n  pinball  coverage
0       0.1  112     0.91      0.07
1       0.5  112     2.30      0.28
2       0.9  112     1.27      0.77
```

Here 70% of the later sales fell between the 0.1 and 0.9 quantiles, not the
80% that you would expect. [Conformal calibration](cqr.md) widens such ranges
with errors from past dates.

## Account for publication delays

`available_at` records when each target arrived. Here sales arrive one day
late, so all models first forecast the missing day before lead 1. Evaluating
leads 1 and 3 still requires the intermediate dates, including lead 2.
A weekly promotion announcement supplies every step through lead 3.
`known_at` must precede the origin strictly. For several known features,
use the latest release time on each row. Historical training examples
use the same delay and release checks.

Use `past` for numeric observations published alongside the target.
For every historical training example, the model pairs traffic with the
latest sales observation at that example's origin. During prediction,
traffic stays at its last published value across the delay and every
forecast step, including recursive paths. The `known` promotion schedule
still changes by target date.

For a panel of stores, pass numeric constants such as
`static=("floor_area",)` and labels like `categorical=("region",)` to
`forecast.probabilistic`. Each must be constant within a store. Each
window learns one-hot columns for categories in its published history.
The same feature roles work with point estimates from `forecast.regression`
in `forecast.backtest` and `forecast.run`.

For live forecasts omit `windows` and supply promotion values and
publication dates for every future row through the last lead. Leave
future targets and traffic blank.
