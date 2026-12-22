# Sample a forecast before residuals are available

Use a model's own intervals to estimate the probability of exceeding a
threshold on a particular day. Run
`python -m pip install "falak-ml[statsforecast]"` for this example.

```python
import pandas as pd
from statsforecast.models import Naive

from falak_ml.forecast import (
    probabilistic,
    sample_quantiles,
    statsforecast_samples,
)

history = pd.DataFrame(
    {
        "unique_id": "north",
        "ds": pd.date_range("2025-01-01", periods=12),
        "y": [11.0, 10, 13, 12, 15, 12, 10, 14, 15, 13, 14, 15],
    }
)
model = statsforecast_samples(Naive(), num_samples=500, seed=11)
rows = probabilistic(history, {"naive": model}, horizon=4)
print(sample_quantiles(rows, [0.1, 0.5, 0.9]))
print(rows["prediction"].gt(17).groupby(rows["ds"]).mean())
```

For an existing quantile forecaster, wrap it in
`marginal_samples(model, num_samples=500, seed=11)`. Supply at least
two ordered quantiles per key on the same probability grid. The grid
may be asymmetric. Each draw uses linear interpolation between adjacent
quantiles. Draws outside the grid take its nearest endpoint, so expand
the grid before estimating a rare event in the tail.

The sampler draws independently across series and dates. Use it for
one date at a time. For weekly totals or scenarios involving several
series together, use a model that preserves the dependence between
observations.
