# Which observations changed the forecast?

Use `explain` to see whether a recent observation changed tomorrow's prediction
or helped the model get the direction right. Choose a model and a group of
inputs. Falak refits the model with that group changed at each historical
origin, then pairs both forecasts with the same held-out target.

## Trace one decision

```python
import pandas as pd

from falak_ml.forecast import explain, seasonal

data = pd.DataFrame(
    {"ds": pd.date_range("2025-01-01", periods=4), "y": [5, 8, 7, 9]}
)
result = explain(
    data,
    {"cycle": seasonal(2)},
    horizon=1,
    windows=1,
    lag_groups={"latest": [1], "earlier": [2]},
    live=True,
)
columns = ["group", "prediction", "perturbed", "change", "direction_changed"]
print(result.backtest[columns].to_string(index=False))
print(result.future[columns].to_string(index=False))
```

The historical run predicts January 4 using only January 1–3. The model
repeats a two-day cycle, so it predicts **8**. The last observation was 7
and the actual was 9. The forecast correctly predicted a rise.

| Input changed | Original | Refit | Change | Absolute error after refit | Direction after refit |
| --- | ---: | ---: | ---: | ---: | --- |
| Latest, January 3 | 8 | 8 | 0 | 1 | Up |
| Earlier, January 2 | 8 | 5 | −3 | 4 | Down |

Replacing January 2's value with January 1's increases the error by 3 and
flips the direction. For January 5 the two-day cycle now uses January 3.
`result.future` shows the effect on that next forecast without assigning
it an accuracy score.

## Compare groups over time

This example tests whether a model benefits from recent sales, last week's
sales, or correctly timed promotion data. It uses a promotion schedule
published before the first sales date.

```python
import numpy as np

from falak_ml.forecast import regression

dates = pd.date_range("2025-01-01", periods=100)
promo = (dates.day_of_week == 5).astype(int)
sales = pd.DataFrame(
    {
        "ds": dates,
        "y": 40 + np.arange(len(dates)) % 5 + 12 * promo,
        "promo": promo,
        "known_at": pd.Timestamp("2024-12-15"),
    }
)
audit = explain(
    sales,
    {"ridge": regression(), "weekly": seasonal(7)},
    horizon=2,
    windows=12,
    known=["promo"],
    lag_groups={"recent": [1, 2], "last week": [6, 7]},
    feature_groups={"promotion timing": ["promo"]},
)
metrics = ["model", "group", "horizon", "n", "delta_mae", "delta_miss_rate"]
print(audit.importance[metrics].round(3).to_string(index=False))
```

Each row averages paired predictions over series and origins at a single
lead time. Every scored target has equal weight.

| Column | How to read it |
| --- | --- |
| `delta_mae` | Increase in mean absolute error after refitting. Positive values favor the original inputs. |
| `delta_miss_rate` | Increase in the share of wrong directions. A value of 0.05 means five percentage points more misses. |
| `mean_abs_change` | Average size of the prediction change in target units. |
| `direction_flip_rate` | Fraction of predictions that changed between up, flat and down. |

For the weekly model at lead 2, changing last week’s sales increases mean
absolute error by 0.583 units but reduces wrong directions by 66.7 percentage
points on these twelve forecasts. Check both metrics when choosing inputs.

A prediction can change direction and still be wrong. Both runs use the
original last released target as their reference, even when the perturbation
changes that training observation. Inspect `audit.backtest` by `unique_id`,
`origin` and `horizon` to find the affected forecasts.

## What changes during a refit?

- **Target lags** count backward from the common training cutoff. Lag 1 is
  the last released training value. Each selected observation takes the
  nearest earlier unselected value of its own series. Masking lags 1 and 2
  therefore fills both with lag 3. Keep at least one earlier observation
  within `max_history` for the largest lag.
- **Feature groups** delay the selected training covariates by one period
  within each series. The first training row stays unchanged. The published
  covariates for the forecast horizon and any publication gap remain intact.
  Set `live=True` to explain the next forecast, supplying future rows with
  blank targets and covariates known before that origin.
- **Availability** follows the [forecasting rules](forecasting.md) at every
  origin. A delayed target can move the cutoff back several periods. The
  paired rows record `train_end`, `bridge` and `reference` for inspection.

With neither group argument, Falak tests lag 1. Each model runs once on the
original inputs and once per group at each origin. Use fresh fits and fixed
random seeds so randomness does not obscure the change. Each experiment
measures the sensitivity of the entire fitted forecast to one intervention.
Groups can overlap and their effects need not add up. If you use these
results to choose features, evaluate that choice on a later untouched period.
