# Tune a model and compare held-out forecasts

Suppose you want to know whether choosing the regularization strength
each week improves on using the same value every week. Test that decision
rule by repeating the whole search at each historical forecast date.

Run the [example](../examples/nested_search.py) from the repository root.

```sh
python -m pip install 'falak-ml[train]'
python examples/nested_search.py
```

## Decide what to test

Set aside a final period before you inspect any scores. Choose your models,
parameter grid, window lengths, feature definitions and comparison method
using the earlier development data. For your own inputs, follow the
[training guide](training.md) and keep a consistent [feature schema](schema.md).
The example uses a synthetic history with one decision per day.

```python
from falak_ml import comparison, dataset, selection, training

history = dataset.read_csv(
    "examples/observations.csv", features=("signal", "activity")
)
# Newer scikit-learn releases use alpha = 1 / C.
if "logisticregression__alpha" in training.make_model().get_params():
    grid = {"logisticregression__alpha": [10.0, 2.0, 0.5, 0.1]}
else:
    grid = {"logisticregression__C": [0.1, 0.5, 2.0, 10.0]}
result = selection.nested_search(history, param_grid=grid)
for choice in result.selections:
    print(choice.fold, choice.parameters, choice.scores)

fixed = training.evaluate(history)
gap = comparison.paired(result.evaluation, fixed, block_size=7)
print(gap.difference, gap.lower, gap.upper)
```

For continuous targets, pass `task="regression"` to both evaluation calls
and to the final fit. Use a grid such as `{"ridge__alpha": [0.1, 1.0, 10.0]}`
for the default regression pipeline. To use your own estimator, supply a
cloneable scikit-learn model or pipeline with `model=`. Inspect
`model.get_params()` for available names. Keep learned preprocessing in
the pipeline and set random seeds on stochastic steps.

## What each fold measures

1. The first outer test begins after `train_days=28` plus any
   `embargo_days`. Each subsequent test moves ahead by `test_days=7`.
   The training history expands. Days are 24-hour periods in UTC.
2. Inside each eligible outer training set, every candidate runs the same
   walk-forward evaluation. The defaults are `inner_train_days=14` and
   `inner_test_days=7`. At both levels, each training decision must precede
   the embargo and its label must be known strictly before the test window.
   Each fit starts from a fresh clone.
3. Each candidate receives a pooled loss over the inner validation rows.
   Each row has equal weight. The first minimum in scikit-learn
   `ParameterGrid` order wins. If the search has no usable folds or a
   candidate fails, the run stops. Check the history length, label delays
   and class counts before reducing window sizes.
4. The winner is fit on all eligible outer training rows. Its next window
   of predictions contributes to `result.evaluation`. Use this evaluation
   to assess the entire procedure. The inner scores in `result.selections`
   explain each choice.

## Read the paired difference

The difference is **candidate loss minus benchmark loss**. Negative favors
the candidate. Binary forecasts use Brier score and regression uses mean
absolute error. Both evaluations must agree on metric, source fingerprint
when recorded, and each row's index, fold, decision time and outcome.
Omit `fixed` to compare against the training prevalence or median from
each outer fold.

On the example, the tuned and fixed Brier scores are about 0.2121 and
0.2133. The paired difference is about −0.0013, with an approximate 95%
interval of [−0.0085, +0.0060]. This small sample is compatible with either
model having lower loss.

The interval uses a paired circular block bootstrap. Choose `block_size`
in **distinct observed decision times** to cover plausible dependence,
including overlapping forecast horizons. Seven means one week only for a
daily series without gaps. Every draw samples contiguous blocks with
replacement, wrapping at the end. The last block is trimmed to restore
the original number of timestamps. Simultaneous rows stay together.
Each draw averages the loss differences across its sampled rows.
The bounds are the two tail percentiles across draws. Defaults are
`confidence=0.95`, `resamples=5000` and `seed=42`.

This calculation holds the fitted forecasts fixed. It assumes the loss
differences are roughly stationary and the chosen blocks capture their
dependence. Two blocks are the minimum accepted input. With few independent
blocks or a changing data regime, coverage can be poor. Repeated comparisons
and choosing a winner on these scores can also exaggerate improvements.
Use the reserved period once after settling on the procedure.

## Fit for subsequent decisions

Repeat the same search on all resolved development rows and fit the winner.
The final choice may differ from any particular outer fold. Use the same
grid, pipeline, task, inner windows and embargo as in the evaluation.

```python
fitted, choice = selection.tune_and_refit(history, param_grid=grid)
future = dataset.read_csv(
    "examples/future.csv", features=history.features, target=None
)
print(choice.parameters, fitted.predict(future))
```

Keep the final selection record with the grid and evaluation. A nested
evaluation can include several parameter settings, so it cannot identify
a single fixed model for `training.refit(..., evaluation=...)`.
