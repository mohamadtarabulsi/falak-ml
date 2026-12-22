# Use inputs that run at different levels

One store sells at $4 and another at $40. One city averages 8°C and another
27°C. A shared model that sees only the raw number learns little from it,
because the same value is high for one series and low for another.

`Predictor` handles this for you. It keeps each input and adds a copy that
says how far the value is from that series' usual level.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = pd.date_range("2025-01-01", periods=200)
rng = np.random.default_rng(1)
parts = []
for index in range(5):
    temp = 20 + 4 * index + rng.normal(scale=3, size=200)
    parts.append(pd.DataFrame({
        "unique_id": f"meter-{index}",
        "ds": days,
        "temp": temp,
        "known_at": days - pd.Timedelta(14, "D"),
        "y": 50 + 10 * index + 3 * temp + rng.normal(size=200),
    }))
power = pd.concat(parts, ignore_index=True)

for choice in (False, None):
    model = forecast.regression(scale_inputs=choice)
    predictor = forecast.Predictor(7, known=["temp"], metric="mae")
    predictor.fit(power, {"ridge": model}, windows=4)
    print(choice, predictor.leaderboard()["mae"].min().round(2))
```

```text
False 6.92
None 0.83
```

The noise in this example averages 0.8, so little is left to improve.

## What gets a copy

An input in `known` or `past` gets one when its usual level or its spread
differs between series. These keep a single column:

- flags with two values, such as a holiday,
- inputs that every series shares, such as an interest rate, and
- inputs that never change within a series, such as a store's size.

The level and spread are the mean and standard deviation over the training
rows. Each backtest date uses only rows released before it. An input that
barely moved in training can jump later, so copies stop at 1.5 times the most
unusual value seen in training. The original column has no limit.

In `feature_names` and SHAP values, the copy of `temp` ends in `_vs_usual`.
You still supply only `temp`, and `feature_importance` moves both together.
Saved models keep the levels. A new series gets its own from its history.

## Choose for yourself

Set `scale_inputs` on `regression` or `lag_regression`:

| Value | Effect |
| --- | --- |
| `None` | The default. `Predictor` and `StaggeredPredictor` add copies, other functions don't |
| `True` | Also adds copies in `run`, `backtest`, `regression_backtest`, `fit_regression`, `fit_delayed` and the staggered functions |
| `["temp"]` | Adds copies of these inputs only |
| `False` | Never adds copies |

By default predictors also leave a model alone if it has `scale=False` or
settings that refer to columns by position, such as monotonic constraints.
Quantile and forest models take the same option. Distributed training raises
an error if you ask for copies. Neural models and the Polars functions have
no such option, so add the scaled column to your data yourself.

## Add a copy yourself

[`masked_tabular`](masked-tabular.md) has no such option. Divide the input by
its average for each series and pass both columns. Take that average from
dates before the first tested forecast. An average over all dates tells the
tested models something about later prices.

This example has 30 products that cost between $2 and $200. Some days have a
30% discount, which almost triples sales. It needs LightGBM:
`python -m pip install "falak-ml[forecast]" "lightgbm>=4.6,<5"`.

```python
import lightgbm
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(8)
days = pd.date_range("2025-01-01", periods=180)
parts = []
for index, usual_price in enumerate(np.geomspace(2, 200, 30)):
    price = usual_price * np.where(rng.random(180) < 0.15, 0.7, 1.0)
    demand = rng.uniform(20, 80) * (price / usual_price) ** -3
    parts.append(
        pd.DataFrame(
            {
                "unique_id": f"product-{index}",
                "ds": days,
                "y": demand * rng.normal(1, 0.05, 180),
                "price": price,
                "known_at": days - pd.Timedelta(30, "D"),
            }
        )
    )
sales = pd.concat(parts, ignore_index=True)
horizon, windows = 14, 3

# Average only the prices from before the first tested forecast.
first = days[-horizon * windows]
usual = sales[sales["ds"] < first].groupby("unique_id")["price"].mean()
sales["relative_price"] = sales["price"] / sales["unique_id"].map(usual)

trees = lightgbm.LGBMRegressor(objective="l1", learning_rate=0.05, verbose=-1)
model = forecast.transform(
    forecast.masked_tabular(trees, lags=(1, 2, 7, 14)), scale="mean_abs"
)
for known in (["price"], ["price", "relative_price"]):
    rows = forecast.backtest(
        sales, {"trees": model}, horizon=horizon, windows=windows, known=known
    )
    error = (rows["prediction"] - rows["actual"]).abs().sum()
    print(known, round(error / rows["actual"].sum(), 3))
```

```text
['price'] 0.157
['price', 'relative_price'] 0.039
```

With the raw price the error is 16% of sales. The relative price shows a
discount for every product, and the error falls to 4%. For live forecasts use
all past dates for the average. On 319 grocery products and six forecast
dates the copy lowered the MASE from 0.901 to 0.892.

## Effect on real data

| Data and known input | Raw input | With copies |
| --- | ---: | ---: |
| Hourly power, 11 GEFCom 2012 zones, temperature | 0.519 | 0.507 |
| Hourly power, 8 GEFCom 2017 zones, temperature | 0.415 | 0.360 |
| Hourly power, 6 European countries, weather | 0.468 | 0.463 |
| Monthly sales, 316 Favorita store lines, promotions | 0.983 | 0.959 |

Each value is the MASE of the blend that `Predictor` builds from ridge, extra
trees and gradient boosting. Lower is better. Power uses 1,500 hours and six
24-hour windows, and sales use 30 months and three 3-month windows. Ridge by
itself got slightly worse on the first and third rows. The data come from
[fev-bench](https://huggingface.co/datasets/autogluon/fev_datasets).
