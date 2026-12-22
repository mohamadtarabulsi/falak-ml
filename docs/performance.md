# Walk-forward evaluation performance

From the repository root with uv installed, run the
[benchmark](../benchmarks/performance.py) with the locked training packages.

```sh
uv sync --locked --python 3.11 --extra train
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync \
  python benchmarks/performance.py
```

The script loads the 84 synthetic [observations](../examples/observations.csv)
once. Each trial calls [evaluate](../src/falak_ml/training.py) with
`signal` and `activity` as inputs. Timing includes expanding splits, purging,
a fresh linear classifier fit per fold, prediction and scoring. Imports,
CSV parsing and result checks are outside the timed interval.

| Workload | Brier score | Local median | CI limit |
| --- | ---: | ---: | ---: |
| 8 folds, 56 predictions | 0.213327 | 0.019821 s | 0.50 s |

This measurement used Linux x86-64, AMD EPYC 9V74, CPython 3.11.18,
NumPy 2.4.6, SciPy 1.17.1 and scikit-learn 1.9.1. The script warms up
once, then reports the median of five wall times from `time.perf_counter`.
Every trial must reproduce the fold count, prediction count, metric and
score rounded to six decimals. A mismatch or a median above the limit
gives a nonzero exit status.

The limit allows roughly 25 times the local median for shared runners.
This catches large slowdowns but gives little information about small
changes, larger datasets or other estimators. Before changing a limit,
rerun both revisions on the same idle runner with the same interpreter,
thread settings and lockfile. Investigate any changed score separately.
