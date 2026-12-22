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
        "known_at": days - pd.Timedelta(days=14),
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
