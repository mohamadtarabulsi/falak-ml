# Ask what happens if a price or a plan changes

`what_if` forecasts your plan once more with changed inputs, and shows both
forecasts side by side. It needs a fitted `Predictor` with inputs that are
[known ahead](forecast-exogenous.md).

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

rng = np.random.default_rng(0)
dates = pd.date_range("2025-01-01", periods=207)
price = rng.choice([8.0, 9.0, 10.0, 11.0], len(dates))
price[-7:] = 10.0
sales = pd.DataFrame(
    {
        "unique_id": "coffee",
        "ds": dates,
        "y": 200 - 10 * price + rng.normal(0, 2, len(dates)),
        "price": price,
        "known_at": dates - pd.Timedelta(30, "D"),
    }
)
past, plan = sales[:-7], sales[-7:].drop(columns="y")
models = {"ridge": forecast.regression(lags=(1, 7), windows=())}
predictor = forecast.Predictor(7, known=["price"]).fit(past, models)

answer = forecast.what_if(
    predictor,
    plan,
    {
        "price 1 lower": forecast.Change("price", add=-1),
        "price 20": forecast.Change("price", set=20),
    },
)
print(answer)
```

It prints:

```text
What if price 1 lower?
  The total forecast rises by 69.7 (10%), from 699 to 768.
What if price 20?
  The total forecast falls by 697 (100%), from 699 to 2.01.
  Careful: price was never this far out before (coffee at 20, so far between 8 and 11). No model can know what happens there, so don't rely on the answer.

This repeats patterns from the past and is no proof of cause. If the input used to change for a reason that also moved the target, the answer is wrong. falak_ml.effects estimates cause and effect.
```

Sales were made to fall by 10 for each step in price, so 7 days at a price 1
lower should add 70.

`answer.table` has one row per scenario, series and date, and `answer.totals`
one per scenario. `past_rows` counts the past dates on which the input was at
least that far out. 0 means that the model never saw such a value.

## Describe a change

| You want to… | Write |
| --- | --- |
| Set a value | `Change("price", set=9)` |
| Add or take off an amount | `Change("price", add=-1)` |
| Raise by 10% | `Change("price", multiply=1.1)` |
| Change some dates only | `Change("promo", set=1, start="2025-07-22", end="2025-07-24")` |
| Change some series only | `Change("price", add=1, series=["coffee"])` |

A list of changes happens together. A dictionary compares several scenarios.

## What to watch out for

- **It is a pattern and no proof of cause.** If prices used to fall only when
  demand was weak, the model learns that low prices go with low sales. Use
  `falak_ml.effects` to estimate what a change causes.
- A value outside of what the model has seen gives an answer that means little.
  The report says so.
- Some models, such as `naive` or `theta`, never look at inputs. The report
  names them and says how much weight they have.
- Two inputs that always moved together can't be told apart.
