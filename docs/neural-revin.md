# Normalize each forecast context separately

A store can move to a different demand level after changing its opening
hours. With reversible instance normalization (RevIN), a shared model can
learn patterns relative to each recent window and return forecasts in
the store's original units. Use [a rolling backtest](neural.md) to check
whether this helps when absolute levels also carry information.

Run from the project root with [neural dependencies](neural.md) installed.

```python
from falak_ml import forecast

data = "examples/daily.csv"
recipe = forecast.neural(
    "mlp", context=14, block_size=7, epochs=3,
    use_reversible_instance_norm=True,
)
model = recipe.fit(data)
print(model.predict(data, horizon=7))
```

The default is `False`, which preserves the original network. Set it to
`True` for learned scale and bias with `eps=1e-5`. To fix the scale at one and
bias at zero, use `use_reversible_instance_norm={"affine": False, "eps": 1e-4}`.
Choose `eps` in the range `[1e-12, 1]`. The model archive includes the
settings and any learned weights.

Each training and prediction window uses the mean and population variance
of its own target context after the usual series scaling. The layer divides
the centered target by `sqrt(variance + eps)`, so constant contexts are safe.
The learned scale has a lower bound of `1e-5`. Covariates pass through
unchanged. The model reverses both operations before computing the loss
or returning forecasts. Later recursive blocks recompute statistics using
earlier predictions. No held-out labels or other series enter these
statistics.

This option works with point models and their conditional
`likelihood="quantile"` heads. Each quantile uses the same context statistics.
Parametric likelihoods and the distribution-specific architectures
`deepar`, `ar_gru`, `ar_rnn`, `simple_feedforward` and `wavenet` reject this
option because their output parameters require different transformations.

The layer adapts [Darts RINorm](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/models/components/layer_norm_variants.py#L62-L136).
