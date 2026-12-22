# Check that a model beats no change

Tomorrow's price is often closest to today's. A leaderboard always has a
top model, even when every model on it is worse than repeating the last
value. `compare_no_change` tests each model against that forecast and
states the answer in words.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

rng = np.random.default_rng(4)
days = pd.date_range("2025-01-01", periods=200)
prices = pd.concat(
    pd.DataFrame(
        {
            "unique_id": ticker,
            "ds": days,
            "y": 100 * np.exp(rng.normal(0, 0.01, size=200).cumsum()),
        }
    )
    for ticker in ("AAA", "BBB", "CCC")
)

predictor = forecast.Predictor(horizon=1).fit(prices, windows=20)
report = predictor.compare_no_change()
print(report)
```

These prices are pure noise, and the report says so.

```text
No model clearly beats the no-change forecast over 20 forecast dates. ...
```

`report.winners` holds the models that pass, here an empty tuple. In
`report.table`, `skill` is the share of the no-change error that a model
removes, so 0.05 means 5% less error and a negative value means more.

## Use any backtest

Pass the rows of `backtest`, the `backtest` table of `run` or saved
validation rows. Choose `mae`, `mse` or `smape`.

```python
rows = predictor.validation_predictions()
squared = forecast.compare_no_change(rows, metric="mse", models=["ridge"])
print(squared.table[["model", "skill", "p_holm", "status"]])
```

If your target is already a change, such as a daily return, repeating
yesterday's value is the wrong baseline. Set `target="change"` to compare
with a forecast of zero.

## How the test decides

Losses are averaged over series and leads for each forecast date, because
stocks that move together don't add independent evidence. The test then
looks at how much the gap varies from date to date.

- It needs at least 8 forecast dates. When windows overlap because `step`
  is shorter than `horizon`, it needs four times the overlap. Below that
  the status is `too_few`. Aim for 40 or more to find small improvements.
- `p_holm` corrects for the number of models tested. Try 20 models on
  noise and one will look good by luck without it.
- `better` and `worse` need 95% confidence. Change it with `confidence`.
- Passing is evidence about error, not profit.
  [Subtract trading costs](after-costs.md) before drawing that conclusion.

A `Predictor` without a preset now includes `naive`, so this forecast can
also win the ranking or join the blend.
