# Give the two tails different error budgets

A capacity forecast can tolerate spare capacity more easily than a shortage.
To target 90% coverage with a 2.5% upper miss rate, allocate 75% of the
10% miss budget to outcomes below the interval. Check both tails on a walk
forward evaluation before using the upper limit for planning.

```python
import numpy as np
import pandas as pd

from falak_ml import forecast
from falak_ml.forecast.asymmetric import asymmetric_intervals
from falak_ml.forecast.asymmetric import interval_diagnostics

rng = np.random.default_rng(7)
data = pd.DataFrame({
    "ds": pd.date_range("2024-01-01", periods=160),
    "y": rng.lognormal(3.0, 0.45, 160),
})
history = forecast.backtest(
    data, {"last": forecast.seasonal(1)}, horizon=1, windows=120, level=None
)
limits = dict(level=0.9, lower_tail=0.75)
tested = asymmetric_intervals(history, history, **limits)
summary = interval_diagnostics(tested, **limits, by=("horizon",))
print(summary.to_string(index=False))
future = forecast.predict(data, {"last": forecast.seasonal(1)}, horizon=1)
print(asymmetric_intervals(history, future, **limits))
```

## How calibration works

Every model, series and lead has a separate history of signed residuals
(actual minus prediction). For a forecast at time `t`, only residuals with
`available_at < t` enter the calibration set. Use `window=60` for the last
60 releases in each group. Ties in release time are ordered by forecast
origin. Every target date within a series must have one release and value.

For a calibration set of size *n*, let *a* and *b* be the lower and upper
tail probabilities. Add residuals of ranks ⌊(*n* + 1)*a*⌋ and
⌈(*n* + 1)(1 − *b*)⌉ to the forecast, counting from one. Both limits stay
missing until both ranks exist. The example needs 39 prior releases.
The interval can lie entirely above or below a biased point forecast.
Serial dependence and changing error distributions can separate realized
coverage from the nominal target.

## Reading the diagnostics

Pass the same `level` and `lower_tail` to both functions. Use
`as_of="2024-05-15"` in `interval_diagnostics` to include only observations
released strictly before that time. Each group reports all released rows in
`n` and the subset with both limits in `n_intervals`. The latter is the
denominator for coverage and both miss rates. Observations on a boundary
count as covered. Each gap equals the observed rate minus its target, so a
positive `above_gap` indicates too many outcomes above the upper limit.

`interval_score` averages the width plus the distance of any miss divided
by its tail probability. Smaller is better for the same outcomes, units and
tail budgets. With equal tails this reduces to the usual central interval
score. Compare models over the same set of rows after warmup.
