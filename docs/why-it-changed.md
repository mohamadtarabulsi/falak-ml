# Find out why a forecast changed

`explain_change` compares two forecasts and divides the difference among its
reasons, for every series and date.

```python
import numpy as np
import pandas as pd
from falak_ml import forecast

rng = np.random.default_rng(0)
dates = pd.date_range("2025-01-01", periods=120)
sales = pd.DataFrame(
    {
        "unique_id": np.repeat(["bread", "coffee"], 120),
        "ds": np.tile(dates, 2),
        "y": np.repeat([100.0, 200.0], 120) + rng.normal(0, 3, 240),
    }
)
models = {"ridge": forecast.regression(lags=(1, 7), windows=())}

monday = sales[sales["ds"] < "2025-04-14"]
old = forecast.Predictor(14).fit(monday, models)

# A week later: coffee sold less, and one bread value was corrected.
later = sales[sales["ds"] < "2025-04-21"].copy()
new_week = later["ds"] >= "2025-04-14"
later.loc[new_week & (later["unique_id"] == "coffee"), "y"] -= 40
fixed = (later["unique_id"] == "bread") & (later["ds"] == "2025-04-13")
later.loc[fixed, "y"] += 30
new = forecast.Predictor(14).fit(later, models)

change = forecast.explain_change(old, new)
print(change)
```

It prints:

```text
Forecast for 2025-04-21 to 2025-04-27, 2 series: down 304, from 2,093 to 1,789.
      -269  newer data arrived
     -35.6  past data was corrected

coffee: down 273, from 1,395 to 1,122. 7 new dates came in 20% below the old forecast (-234); past data of other series changed (-38.6).
bread: down 31.7, from 698 to 667. 7 new dates came in 2% below the old forecast (-34.7); 1 past row corrected, by +30 in total (+3).
```

## The four reasons

| Column | What happened |
| --- | --- |
| `new data` | Rows arrived after the older forecast was made |
| `corrections` | Past rows were edited, added or removed |
| `inputs` | Planned inputs, such as a promotion, are no longer the same |
| `models` | Other models, weights or settings are in use |

The reasons add up to the change on every row of `change.table`.
`change.reasons` sums them per series, the largest first, with a sentence for
each.

## How it works

The forecast is made again with one ingredient replaced at a time. The order
matters, so every order is tried and each reason gets its average share. This is
called a Shapley value. Mixtures that neither predictor was trained on need
another fit, six at most.

## What to watch out for

- Both arguments are fitted predictors or files written by `save`. Pass the
  older one first.
- If a predictor uses inputs known ahead, pass the plans of both forecasts as
  `old_future` and `new_future`.
- Only dates that both forecasts cover are compared. A series that only one of
  them has is named in `change.notes`.
- Models that learn from all series together pass a correction in one series on
  to the others. The report then says that past data of other series changed.
