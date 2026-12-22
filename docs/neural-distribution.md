# Inspect raw paths, adjusted paths and the calibration history

Use `forecast.neural_distribution` to ask whether adjusting the distribution
helps at each lead. Both forecasts use the same fitted network, input
history and simulated paths. This isolates the effect of the adjustment.
A separate fit on all available labels would also change the weights.

After [installing PyTorch](neural.md), run this example from the repository
root. It checks three historical issues, each reserving eight earlier
issues to estimate the adjustment.

```python
from falak_ml import forecast

recipe = forecast.neural(
    "deepar", likelihood="negative_binomial", context=14, block_size=3,
    epochs=5, seed=2,
)
settings = dict(
    horizon=3, calibration_windows=8, calibration_stride=1,
    num_samples=200, seed=12,
)
result = forecast.neural_distribution(
    "examples/daily.csv", recipe, windows=3, **settings
)
print(forecast.distribution_scores(result.samples, by=["horizon"]))
print(result.calibration.head())
assert (result.calibration.available_at < result.calibration.origin).all()

live = forecast.neural_distribution("examples/daily.csv", recipe, **settings)
print(live.calibrated.head())
```

Lower CRPS indicates a better distribution for the target value. The
Brier score compares probabilities of an increase, decrease or no change
against the last released observation. Lower is better for this score too.
Use more evaluation windows for a decision about deployment.

## Which dates enter the forecast?

The first calibration issue starts after the last training label. At each
calibration issue, Falak forecasts the next three days using only the
history released by then. It simulates any publication gap and checks
that known covariates were available at that issue. Each scored
calibration target must be released before the outer forecast origin.

The default stride equals the maximum lead, giving disjoint calibration
windows. Here a stride of one uses eight overlapping three-day windows
and covers ten days. The forecasts can share target dates across leads,
so their errors can be dependent. `step` controls spacing between outer
evaluation issues independently. For selected leads such as
`horizon=[1, 3]`, the network still simulates the intervening days.

- `result.raw` gives native draws. Follow one trajectory by filtering on
  `unique_id`, `origin` and `sample`, then sorting by `horizon`.
- `result.calibrated` matches those IDs with adjusted values. Each series
  and lead has its own empirical map from earlier randomized ranks. It
  preserves integer support for counts and cannot extend the simulated
  range. This adjustment gives no guarantee of joint path coverage.
- `result.calibration` records the outer `origin`, inner
  `calibration_origin`, last input date `context_end`, series, lead, target
  date, actual, release timestamp, simulated median and randomized rank
  among simulated values. Ranks close to one indicate an observation near
  the high end of that distribution.
- `result.samples` stacks both forecasts for scoring. When
  `calibration_windows=0`, the default, it contains only the raw forecast.
  Then `calibrated` is `None` and `calibration` is empty.

Pass a [loaded network](neural.md) in place of the recipe to reuse
weights. Its training cutoff must precede every calibration issue.
Include the calibration history in the input, even for a live forecast.
For a single table of calibrated quantiles, use
`forecast.neural_samples` with `quantiles`, `calibration_windows` and
`calibration_stride` inside `forecast.probabilistic`.
