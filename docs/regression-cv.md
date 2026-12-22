# Inspect each rolling fit

Use `regression_backtest` to compare global regressors on an aligned panel
and inspect how well each one fit its own training history.

```python
from falak_ml import forecast

run = forecast.regression_backtest(
    "sales.csv",
    {
        "recursive": forecast.regression(),
        "direct": forecast.regression(strategy="direct"),
    },
    horizon=7,
    windows=6,
    step=7,
    refit=2,
)
print(run.predictions.head())
print(run.fitted.groupby(["model", "fold_origin"]).size())
```

Use `run.predictions` for evaluation. It has the same columns, release
checks and interval calibration as [backtest](../README.md).
`run.fitted` holds in-sample diagnostics only. Each row identifies the
training fold by `model` and `fold_origin`, then the training example by
`unique_id`, `origin`, `horizon` and `ds`. A delay in label publication can
require additional forecast steps before the first scored date. Those
steps count toward direct training leads.

By default, each origin gets a fresh fit. Set `refit=False` to train once
or `refit=k` to refit every k windows, starting at the first. Between
fits the model advances its features with newly released observations
and keeps the same weights and scaling. `max_history` bounds each refit's
training data and must include all intervening observations for an update.
If publication delays grow, a direct or stacked model may need a new fit
to cover additional steps.

All dates between two fits are forecast together, so a model that is fitted
once can go through thousands of hourly dates in about a second. Callbacks,
`transform`, `known_by_horizon`, `output_chunk_shift` and `max_history`
still visit one date at a time.

For recursive models, use `fitted=7` to inspect up to seven steps per
training origin, feeding predictions back into the next step. For faster
evaluation without training diagnostics, set `fitted=False`.

## Weight the training targets and limit future inputs

Suppose your panel includes an order value, a price and a promotion flag.
You know the next day's price but have a promotion schedule for the full
week. Use the order value to give higher-value transactions more influence.

```python
run = forecast.regression_backtest(
    "sales.csv",
    {
        "separate": forecast.regression(strategy="direct"),
        "shared": forecast.regression(strategy="stacked"),
    },
    horizon=7,
    windows=6,
    known=["price", "promo"],
    known_by_horizon={day: ["promo"] for day in range(2, 8)},
    sample_weight="order_value",
    refit=2,
)
```

Weights follow each released target into the training fold by series and
date. They must be finite and nonnegative, with positive weight on at
least one eligible target per fitted lead. They leave the reported errors
and interval calibration unweighted. Between fits no weights are needed
for new observations.

Only direct and stacked models accept a lead selection. An omitted lead
uses every declared column. An empty list uses none. Include all declared
inputs in training history and supply `known_at` strictly before the
forecast origin for any selected forecast inputs. Lead 1 means the first
scored date even when labels arrive late. Steps between released history
and that date use no future inputs. If the number of such steps changes,
refit at that origin so the model can learn the new lead assignments.

See [Backtest transformed panel regressions](regression-cv-roles.md) for a
runnable example with static and past inputs, target differences, callbacks
and a frozen model.
