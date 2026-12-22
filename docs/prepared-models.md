# Fit several regressors on the same histories

Use `PreparedRegression.fit_models` to try multiple learners with the same
lags, release checks and sample weights. Each learner gets an independent
copy of each training batch, so an in-place operation in one fit cannot change
another learner's input. Falak builds the direct design once per lead.

```python
import numpy as np
import pandas as pd
from sklearn import linear_model, tree

from falak_ml import forecast

t = np.arange(84)
sales = pd.DataFrame({
    "unique_id": "west",
    "ds": pd.date_range("2025-01-01", periods=len(t)),
    "y": 40 + 0.5 * t + 7 * np.sin(2 * np.pi * t / 7),
    "volume": 1 + t % 5,
})
prepared = forecast.preprocess_regression(
    sales,
    forecast.regression(strategy="direct"),
    horizon=[1, 7],
    sample_weight="volume",
)
models = prepared.fit_models(
    {
        "ridge": linear_model.Ridge(alpha=0.1),
        "tree": tree.DecisionTreeRegressor(max_depth=4, random_state=1),
    },
    fit_kwargs={"tree": {"check_input": True}},
)
future = pd.concat(
    [fit.predict().assign(model=name) for name, fit in models.items()],
    ignore_index=True,
)
assert future.groupby("model")["horizon"].apply(list).to_dict() == {
    "ridge": [1, 7], "tree": [1, 7]
}
diagnostics = prepared.fitted_values(models["ridge"])
assert set(diagnostics["horizon"]) == {1, 7}
print(future[["ds", "model", "prediction"]])
```

The result maps each name to its own fitted forecaster in request order.
Call `predict` or `update` on each forecaster as after a single `prepared.fit`.

To diagnose training errors later, keep `prepared` and pass the original
fit back to `prepared.fitted_values`. This uses its fitted estimators without
training again. Use `steps=3` to inspect three successive recursive steps.
Updates, transfers and reloaded models may carry different histories and
are ineligible for replay. To retain predictions directly on the model,
pass `fitted=True` when fitting. For recursive models,
`fitted=3` replays three leads at each eligible training origin. For all
strategies, `keep_last_n` limits retained history after training. See
[transformed regression](transformed-regression.md) for target transforms
and [named features](learner-input.md) for column-based selection.

Set estimator hyperparameters when constructing each regressor. Use
`fit_kwargs` only for per-model scalar arguments to `fit`. Falak supplies
the training features and labels, rejects `eval_set` and aligns
[weights](regression-weights.md) by the target row. An invalid learner
or failed fit raises an error for the whole call.

`fitted_values()` describes training rows. To compare learners on later
data, reserve future observations or use
[rolling validation](regression-cv.md).
