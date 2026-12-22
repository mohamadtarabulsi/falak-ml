# Score forecasts after trading costs

A model that changes its mind every day pays the spread every day. The
forecast with the smaller error can be the worse trade.
`score_after_costs` trades each model's forecasts on real prices and
subtracts your own costs.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast

days = pd.to_datetime(["2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06"])
bars = pd.DataFrame(
    {"unique_id": "AAA", "ds": days, "open": [100.0, 102.0, 101.0, 103.0]}
)
calls = pd.DataFrame(
    {
        "unique_id": "AAA",
        "origin": days[:3],
        "horizon": 1,
        "model": "swing",
        "reference": [99.5, 101.8, 101.2],
        "prediction": [101.0, 101.0, 100.0],
    }
)
result = forecast.score_after_costs(calls, bars, spread=0.001, fee=0.0005)
print(result.trades[["ds", "position", "price", "gross", "cost", "net"]])
print(result.summary)
```

The first forecast is above the last known price, so the model buys at
the open of March 3 and pays 100. It sells at 102 the next day and goes
short, then stays short and closes at 103. On $10,000 the three days earn
$200.00, $98.04 and -$198.02 before costs. Half the 0.1% spread plus the
0.05% fee comes to $10 per $10,000 traded, charged once to enter, twice
to reverse and once to close.

## Compare models on their backtests

Pass the rows from `backtest`, `run` or
`predictor.validation_predictions()` with a table of bars. Use
`periods_per_year=252` for a yearly Sharpe ratio on daily bars.

| Column | Meaning |
| --- | --- |
| `gross`, `cost`, `net` | Average return per period before costs, the costs and the difference |
| `turnover` | Average amount traded per period, where 2 is a full reversal |
| `break_even` | Cost per amount traded that uses up the gross profit |
| `sharpe` | Mean net return divided by its standard deviation |

A model is worth a closer look when its `break_even` is well above what
you pay, which is `spread / 2 + fee`.

## When orders fill

A forecast uses data from before its `origin`, so its order fills at the
bar dated `origin`, at the open. Bars without an `open` column fill at the
close of that same bar. Prices from before the fill never enter a return.
If a stock is halted, the order waits for its next bar. The position stays
until the next forecast date, and the last one closes after `horizon`
bars.

By default a model is one unit long when its forecast is above the last
known value and one unit short when it is below. Pass `signal` for
another rule, such as trading only on moves above 0.3%.

```python
def large_moves(rows):
    move = rows.prediction / rows.reference - 1
    return np.where(move.abs() > 0.003, np.sign(move), 0)


print(forecast.score_after_costs(calls, bars, signal=large_moves).summary)
```

## Correct for luck

The best of many models looks good by chance. `returns` has one column of
net returns per model, ready for the
[Deflated Sharpe ratio](algorithms.md) and the probability of backtest
overfitting. Count every model you tried, including the ones you dropped.

```python
from falak_ml.stats.dsr_pbo import compute_dsr

print(compute_dsr(result.decimals("swing"), n_trials=20))
```

Returns use the same capital every period and don't compound. Dividends,
borrowing fees, taxes and the price impact of large orders aren't
included. Give each series its own `spread` or `fee` with a mapping such
as `{"AAA": 0.0004, "BBB": 0.002}`.
