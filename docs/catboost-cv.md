# Choose CatBoost trees with rolling validation

For a shop with known opening schedules and delayed sales, choose the number
of trees against forecasts from several historical issue dates. The event
names go directly to CatBoost as categories. Each fold learns the event
vocabulary from its own positive-weight training examples.

```sh
python -m pip install "falak-ml[forecast]" "catboost>=1.2.8,<2"
```

## Forecast two days of sales

Here a day's sales arrive exactly at the next issue time. The model must
predict through that missing day before reaching the two requested dates.
The schedule is already known for all three dates.

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import fit_boosted_cv, regression

dates = pd.date_range("2025-01-01", periods=92)
events = np.where(dates.day_of_week >= 5, "weekend", "weekday")
schedule = pd.DataFrame({"ds": dates, "event": events, "known_at": dates[0]})
sales = schedule.iloc[:90].assign(
    y=10 + np.arange(90) % 3 + 8 * (events[:90] == "weekend"),
    available_at=dates[:90] + pd.Timedelta(1, "D"),
)
run = fit_boosted_cv(
    sales,
    "catboost",
    model=regression(strategy="stacked", scale=False),
    windows=3,
    horizon=2,
    categorical_known=["event"],
    rounds=20,
    eval_every=5,
)
print(run.history[["iteration", "validation_mae"]])
print(run.best_iteration)
assert run.bridge == 1
forecast = run.predict(future=schedule.iloc[89:])
assert forecast["ds"].tolist() == dates[90:].tolist()
print(forecast)
```

Supply every scheduled date through the final lead, including the bridge.
A schedule published at or after the forecast issue is too late. An unseen
category causes an error even when the event appears in a later fold. Choose
a category mapping before validation if rare events need a common label.

## Training and evaluation

CatBoost trains the requested `rounds` once per fold and learner. At each
evaluation, Falak forecasts using only the first trees through the current
round. For recursive forecasts this means rebuilding the entire path using
that tree count, including the model's own earlier predictions. Patience
and callbacks can stop evaluation early. To limit CatBoost training cost,
reduce `rounds` or use a shared stacked learner instead of one per lead.

The best round across windows sets the budget for a fresh fit on released
history. Use [rolling validation](boosting-cv.md) to apply lead weights,
compare directional errors or reserve an untouched final evaluation window.
