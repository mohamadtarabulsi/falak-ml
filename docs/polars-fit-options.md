# Give each Polars model its own fit options

Use `fit_kwargs` to pass scalar arguments to each estimator's `fit` method.
The keys match the names in `models`. This lets two clones of one regressor
share the same training examples while using different fitting rules.

```python
import numpy as np
import polars as pl
from sklearn.base import BaseEstimator, RegressorMixin
from falak_ml import forecast

class WeightedLevel(RegressorMixin, BaseEstimator):
    def fit(self, features, y, *, sample_weight=None, offset=0.0):
        self.level_ = np.average(y, weights=sample_weight) + offset
        return self

    def predict(self, features):
        return np.full(len(features), self.level_)

panel = pl.DataFrame({
    "unique_id": ["store"] * 20,
    "ds": range(20),
    "y": range(20),
    "volume": range(1, 21),
})
run = forecast.polars_run(
    panel,
    {"average": WeightedLevel(), "adjusted": WeightedLevel()},
    freq=1,
    horizon=2,
    windows=3,
    sample_weight="volume",
    fit_kwargs={"adjusted": {"offset": 1.5}},
)
pred = run.future
average = pred.filter(model="average")["prediction"]
adjusted = pred.filter(model="adjusted")["prediction"]
np.testing.assert_allclose(adjusted - average, 1.5)
print(run.leaderboard)
```

The options apply at each refit and each trained lead in `polars_cv`,
`fit_polars` and `polars_run`. For a pipeline step named `level`, use
`{"adjusted": {"level__offset": 1.5}}`. Set constructor options directly
on the estimator. Unknown fit keywords raise an error from that estimator.

Falak accepts strings, booleans, finite numbers and `None`. Row arrays and
external validation sets could break time alignment across folds. Supply
weights through a panel column with `sample_weight` so each model sees
weights for exactly the eligible target dates. Each clone receives separate
copies of the numeric features, targets and weights.

Use `before_predict` and `after_predict` for changes at prediction time.
These callbacks receive Polars frames and must preserve the row keys.
