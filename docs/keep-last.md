# Limit history in a fitted regression

Use `keep_last_n` to bound the recent target values held for each series and
the dates returned by `fitted_values()`. This is useful when retaining
diagnostics across many series and forecast leads. Fit on the full training
data, then keep the last six target dates for inspection.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from falak_ml import forecast

history = pd.DataFrame(
    {"ds": pd.date_range("2025-01-01", periods=50), "y": range(50)}
)
model = forecast.fit_regression(history, horizon=3, fitted=3, keep_last_n=6)
assert model.retained_history == 6
assert model.fitted_values()["ds"].nunique() == 6

with TemporaryDirectory() as directory:
    path = Path(directory) / "model.npz"
    forecast.save_regression(model, path)
    restored = forecast.load_regression(path)

observation = pd.DataFrame({"ds": [model.origin], "y": [50]})
updated = restored.update(observation)
pd.testing.assert_frame_equal(
    updated.predict(), model.update(observation).predict(), check_exact=True
)
```

The same argument works with `PreparedRegression.fit()`. Omitting it preserves
the default retention policy. Use a positive integer. The smallest safe value
is one less than the longest lag or window, with a minimum of one. With the
default seven-period window, the model already holds the current feature
vector. Six past targets plus one new observation suffice to compute the
next vector. Smaller limits raise an error. A larger limit never expands
the lag history beyond the feature requirements.

- `retained_history` counts lag values per series. A fresh transfer still needs
  enough observations to construct the full feature vector. Updates must
  satisfy the same calendar and publication checks as the original model.
- `fitted` controls which leads to record. The cap applies to distinct target
  dates per series, retaining all eligible leads on those dates. Fitted
  diagnostics are available on the original fit and are omitted from the
  saved model.
- The limit applies after fitting. It does not cap training memory, prepared
  data, estimator internals, running feature statistics or the anchors
  needed to invert target transformations.
