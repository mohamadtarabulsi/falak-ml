# Evaluate time-ordered predictions

Use the [installation instructions](quickstart.md#scan-your-own-csv) for the base package.
Run examples that use files from `examples/` from the repository root.

[Validation API](api/validation.md) · [Forecasting API](forecast-api.md) · [All guides](guides.md)

## Working with your own models

| Goal | Guide |
| --- | --- |
| Check when each value became known and enforce units and ranges | [Feature schemas](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/schema.md) |
| Compute custom inputs without looking ahead | [Feature engineering](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/features.md) |
| Reproduce a run or compare two estimators | [Experiment records](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/experiments.md) |
| Check for input drift and changes in prediction error | [Monitoring](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/monitoring.md) |
| Reproduce 359 forecasts on historical bike rentals | [Historical benchmark](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/historical.md) |
| Review runtime budgets, release checks and rollback | [Performance](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/performance.md) and [operations](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/operations.md) |

See the [release notes](https://github.com/mohamadtarabulsi/falak-ml/blob/main/CHANGELOG.md) for changes to prediction checks and
saved models.

## Quickstart

**Can a one-hour gap still leak information?** Suppose you issue a
forecast every hour and each outcome takes two hours to observe.
Build the first walk-forward split using both timestamps.

```python
import datetime
from falak_ml.cv import walkforward

hour = datetime.timedelta(hours=1)
start = datetime.datetime(2025, 1, 6, 9, tzinfo=datetime.UTC)
times = [start + i * hour for i in range(8)]
ends = [time + 2 * hour for time in times]
splitter = walkforward.WalkForwardSplitter(
    train_window=5 * hour, embargo=hour, test_window=2 * hour, step=hour)
fold = next(splitter.split(times, label_ends=ends))
print(fold.train_indices, fold.purged_indices, fold.test_indices)
```

```text
(0, 1, 2, 3) (4,) (6, 7)
```

The test starts at **15:00 UTC**. The 13:00 forecast is outside the gap,
but its outcome becomes known exactly when testing begins. The splitter
removes it because label intervals include both endpoints.

| Decision time (UTC) | Row indices | Result |
| --- | --- | --- |
| 09:00–12:00 | 0–3 | Train on labels that resolve before 15:00. |
| 13:00 | 4 | Purge the label that reaches the test window. |
| 14:00 | 5 | Exclude the decision inside the one-hour embargo. |
| 15:00–16:00 | 6–7 | Evaluate on these two forecasts. |

Use timezone-aware timestamps and check feature availability separately.
To record split decisions, create an empty list named `records` and pass
`evaluation_log=records.append` to the `WalkForwardSplitter` constructor.

## Reserve a final test period

Choose a period for one final test before you compare models. Every look at
its outcomes makes the next result too good. This example reserves the last
month of 2025 and leaves out two days before it.

```python
import datetime
import pathlib
from falak_ml import lockbox
from falak_ml.lockbox import local

first = datetime.date(2025, 1, 1)
days = [first + datetime.timedelta(days=i) for i in range(365)]
spec = lockbox.resolve_research_window(
    window_start=days[0], window_end=days[-1], sessions=days,
    config=lockbox.LockboxConfig(months=1, embargo_sessions=2))
print("Develop with outcomes known by", spec.research_end)

def evaluate(start, end):
    return f"Tested on {start} to {end}"  # Read and score these rows here.

claims = local.LocalClaims(pathlib.Path.home() / "sales-2025.sqlite")
for attempt in range(2):
    try:
        print(lockbox.evaluate_once(spec, claim=claims, evaluate=evaluate))
    except lockbox.LockboxAlreadyOpened as error:
        print(error)
```

```text
Develop with outcomes known by 2025-11-30
Tested on 2025-12-03 to 2025-12-31
The dates 2025-12-03 to 2025-12-31 were not granted. An earlier evaluation may have used some of them. Reserve later dates
```

The claim is saved before `evaluate` runs, so a second look is refused in
later runs too, and also after a crash. Run the example again to see it.
Give the store an absolute path that all runs share. A relative path names
another store in each folder, and a new store allows a new look.

## Methods and references

See the [algorithm notes](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/algorithms.md) for pseudocode and worked
examples of purging, embargoes and one-time holdout evaluation.

| Module | What it does |
| --- | --- |
| [`dataset`](https://github.com/mohamadtarabulsi/falak-ml/blob/main/src/falak_ml/dataset.py) and [`features`](https://github.com/mohamadtarabulsi/falak-ml/blob/main/src/falak_ml/features.py) | Load numeric inputs and build trailing features from a CSV, optionally by series. |
| [`training`](https://github.com/mohamadtarabulsi/falak-ml/blob/main/src/falak_ml/training.py) | Evaluate binary classifiers and regressors on later observations and fit a final model for new data. |
| [`cv`](https://github.com/mohamadtarabulsi/falak-ml/tree/main/src/falak_ml/cv) | Purged k-fold, combinatorial purged cross-validation, walk-forward splits, disjointness, feature availability, sample weights, fractional differencing and block permutations. See [López de Prado, chapters 4, 5, 7 and 12](https://www.oreilly.com/library/view/advances-in-financial/9781119482086/). |
| [`labels`](https://github.com/mohamadtarabulsi/falak-ml/tree/main/src/falak_ml/labels) | [López de Prado's triple barrier](https://www.oreilly.com/library/view/advances-in-financial/9781119482086/) follows closing timestamps to the first profit, loss or time barrier. Incomplete observations without a hit remain unlabeled. |
| [`stats`](https://github.com/mohamadtarabulsi/falak-ml/tree/main/src/falak_ml/stats) | Decimal implementations of the [Deflated Sharpe Ratio](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf) by Bailey and López de Prado with a [conservative variance floor](https://github.com/mohamadtarabulsi/falak-ml/blob/main/docs/algorithms.md#deflated-sharpe-variance-floor), [probability of backtest overfitting](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf) by Bailey, Borwein, López de Prado and Zhu, and [Kish design effects](https://www.medicine.mcgill.ca/epidemiology/hanley/statbook/Kish1957.pdf) for effective sample sizes. |
| [`conformal`](https://github.com/mohamadtarabulsi/falak-ml/tree/main/src/falak_ml/conformal) | Grouped [conformal predictive distributions](https://proceedings.mlr.press/v60/vovk17a.html) and [Venn–Abers calibration](https://arxiv.org/abs/1211.0025) from Vovk and colleagues. Includes [adaptive conformal inference](https://arxiv.org/abs/2106.00170) from Gibbs and Candès. Optional proportional and derivative terms draw on Angelopoulos, Candès and Tibshirani, [Conformal PID Control for Time Series Prediction](https://proceedings.neurips.cc/paper_files/paper/2023/hash/47f2fad8c1111d07f83c91be7870f8db-Abstract-Conference.html) (NeurIPS 2023). Estimate seven quantiles from one calibration sample. Pass the band registry explicitly. |
| [`calibration`](https://github.com/mohamadtarabulsi/falak-ml/tree/main/src/falak_ml/calibration) | Isotonic regression, [beta calibration](https://proceedings.mlr.press/v54/kull17a.html) by Kull, Silva Filho and Flach, shrinkage and blends. Compare paired Brier losses with a fixed-sample [Wilcoxon test](https://doi.org/10.2307/3001968) or a separate sequential z-test. |
| [`coverage`](https://github.com/mohamadtarabulsi/falak-ml/tree/main/src/falak_ml/coverage) | Measure elapsed sessions using actual opens and closes. Check the seven quantiles and central band after thinning overlapping horizons and reducing counts for dependence. Reports binomial tests with a Bonferroni correction. |
| [`canary`](https://github.com/mohamadtarabulsi/falak-ml/tree/main/src/falak_ml/canary) | Refit with shuffled labels or blocks and flag unusually good discrimination or loss. An optional paired comparison checks quantile loss. |
| [`lockbox`](https://github.com/mohamadtarabulsi/falak-ml/tree/main/src/falak_ml/lockbox) | Reserve a final window with a session embargo. Claim it atomically before evaluation using a callback or the local SQLite implementation. See the [example](#reserve-a-final-test-period). |
| [`modelcard`](https://github.com/mohamadtarabulsi/falak-ml/tree/main/src/falak_ml/modelcard) | Render stored facts as Markdown or HTML. The structure draws on the historical [SR 11-7 model risk guidance](https://www.federalreserve.gov/boarddocs/srletters/2011/sr1107.pdf). It provides no compliance assessment. |

## Designing an evaluation

- Provide the earliest **known** time for each input, including publication
  delays and revisions. Bar opening timestamps alone cannot establish when
  a close was observable. The guards depend on the timestamps supplied.
- Combinatorial splits may train on later dates. Use walk-forward splits
  for forward-only evaluation. Keep tuning data and the holdout disjoint.
  A tuning slice can be empty when there is too little data for both.
- A shuffled-label control can expose a target join rebuilt on each fit.
  A fixed future feature may lose its association under shuffling and escape
  detection. Check its availability separately. A clean control proves
  neither independence nor absence of leakage.
- Coverage thinning assumes aligned daily observations and a common horizon.
  Use actual intervals to identify overlap for irregular intraday labels.
  Effective counts approximate dependence. Choose the minimum effective
  sample size in advance. Insufficient evidence is inconclusive.
- Predictive coverage depends on calibration data and exchangeability.
  Sparse groups, distribution shifts and serial dependence can invalidate
  nominal guarantees. Update online procedures only after outcomes arrive.
- Supply the full set of trials for selection-bias statistics. Preplan
  sequential looks and persist the previous look fraction. Repeated use of
  a fixed-sample test does not control the overall error rate.
- Every evaluator must use the same persistent claim store. A failed
  evaluation still consumes its claim. Deleting or replacing the store
  defeats the protection.
