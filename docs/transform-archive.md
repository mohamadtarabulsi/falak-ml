# Save a transformed regression

Save the fitted model once and predict in the original units in another
process. This example checks that the forecasts match exactly after loading.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from falak_ml import forecast

day = np.arange(90)
sales = pd.DataFrame({
    "ds": pd.date_range("2025-01-01", periods=len(day)),
    "y": 30 + day / 10 + 3 * np.sin(2 * np.pi * day / 7),
})
recipe = forecast.transform(
    forecast.regression(lags=(1, 7)),
    differences=(7, 1),
    log1p=True,
)
model = forecast.fit_regression(sales, recipe, horizon=7)
with TemporaryDirectory() as directory:
    path = Path(directory) / "sales.falak"
    forecast.save_regression(model, path)
    restored = forecast.load_regression(path)

pd.testing.assert_frame_equal(
    restored.predict(), model.predict(), check_exact=True
)
print(restored.predict())
```

The archive keeps the fitted estimator, series identifiers, recent observations,
last raw targets and per-series transform parameters. It also stores the history
needed to undo each difference and the rules for choosing new differences on
[transfer](transformed-regression.md). Loading does not refit any parameters.
You can update, subset and save the restored model again.

## Supported transformations

- Explicit, automatic and KPSS differencing, up to 256 orders per series.
  The archive preserves [selected forecast leads](sparse-differences.md)
  and the intermediate forecasts needed to invert differences.
- Local scaling, `log1p` and fitted Box-Cox transformations.
- Global scikit-learn `StandardScaler`, `RobustScaler` and `MinMaxScaler`
  with clipping disabled. The archive stores fitted affine parameters.
  Regressions with other transformers are [stored as Python
  objects](persistence.md#save-any-model).

The underlying estimator must support `save_regression`. The versioned
transform state shares the regression archive's 16 MiB metadata limit.
Plain regression archives continue to load with the same API. Older readers
reject archives containing the new transform fields.

The archive contains data, including recent targets. Keep it private if the
training data is sensitive. Use trusted files. The checksum detects accidental
damage and does not authenticate the sender.
