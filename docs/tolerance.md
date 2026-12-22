# How often are forecasts close enough?

If a rental station can cover a miss of 10 bikes with its existing buffer,
compare the fraction of days each forecast stays within 10 bikes. A single
mean error can hide the difference between frequent small misses and a few
large ones.

```python
import numpy as np
import pandas as pd

from falak_ml.forecast import (
    plot_tolerance_curve, run, seasonal, tolerance_curve,
)

days = pd.date_range("2025-01-01", periods=84)
data = pd.DataFrame({
    "ds": days,
    "y": 120 + 35 * (days.day_of_week >= 5) + np.arange(len(days)) // 2,
})
result = run(
    data, {"yesterday": seasonal(1), "week": seasonal(7)},
    horizon=3, windows=14, select=False, ensemble=False, level=None,
)
table = tolerance_curve(
    result.backtest, units="absolute", thresholds=[5, 10, 20],
)
print(table.loc[table.tolerance == 10, ["model", "n_within", "n", "fraction"]])
figure = plot_tolerance_curve(result.backtest, units="absolute")
figure.savefig("tolerance.png")
```

The table uses an inclusive threshold. Run
`python -m pip install "falak-ml[diagnostics]"` for the chart, which draws the
exact steps without rounding errors to a fixed grid. The table alone needs
only the forecast extra.

## Compare like with like

Pass additional backtest tables as positional arguments. Models must have
distinct names and predict the same series, dates and leads against the
same outcomes. Sample paths and quantile forecasts use their median.
Overlapping windows count each issued forecast once.

Use `by=["unique_id", "horizon"]` for separate curves by series and lead.
Set `horizon_weight=[3, 2, 1]` to give the first forecast day three times
the weight of the third. Counts show rows. Only the fraction uses positive
weight magnitudes. A zero weight excludes that lead entirely.

## Scale-free comparisons

The default `units="half_range"` divides absolute misses by half the range
of the actuals in each group. A tolerance of 0.1 then means 5% of the
observed range. With no explicit thresholds the table lists the exact
step positions between zero and one, including both endpoints. The area
under those steps is `evaluate(..., extended=True)`'s `autc` for the
same grouping and weights. A constant group has no range. Use
`units="absolute"` there and whenever thresholds have operational units.

Set service targets before evaluating on a holdout. The observed range is
a retrospective scale that can change with the scoring window.
