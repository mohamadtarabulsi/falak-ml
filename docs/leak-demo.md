# See four leaks caught

**Is a one-day gap enough?** A restaurant predicts meals a week at a time.
The final counts take one to five days to arrive. A fixed one-row gap lets
the model train on counts it would still be waiting for.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mohamadtarabulsi/falak-ml/blob/main/examples/leakage.ipynb)
[Preview the scikit-learn notebook](../examples/leakage.ipynb) · [Scan a CSV](quickstart.md#scan-your-own-csv) · [Train a model](quickstart.md#train-from-csv)

| Training cutoff | Unavailable labels across the same 42 test days |
| --- | ---: |
| `TimeSeriesSplit(gap=1)` | 12 |
| Falak walk-forward using each label's arrival time | 0 |

Try the notebook on this synthetic example, then replace the meal counts
with your own data. The last step fits a scikit-learn pipeline on each fold.

## Run four planted leaks

Use Python 3.11 or later. Install the package from PyPI and clone the
repository for the [demo script](../examples/planted_leak_demo.py) and
sample CSV files. Choose a new output directory for each run.

```sh
python -m pip install falak-ml
git clone --depth 1 https://github.com/mohamadtarabulsi/falak-ml.git
cd falak-ml
python examples/planted_leak_demo.py --output demo-run
```

The demo uses a synthetic random walk with a fixed seed.

```text
Availability guard caught tomorrow's return (0.01288)
Purge and embargo caught 8 overlapping labels and 2 rows inside the embargo in fold 2
Constant predictor passed 3 shuffles.
Shuffled-label canary caught a target join. Shuffled iid labels beat AUC, Brier limits at seed 8
Lockbox caught reuse of 29 reserved dates
Model card written to demo-run/card.md
```

The planted target join gives the predictor a perfect hit rate and a Brier
score of zero on **205 held-out rows**. It also predicts shuffled labels, so
the model card rejects it. These four purged folds allow training on either
side of each test window. The [CSV trainer](quickstart.md#train-from-csv) uses past rows only.

Open `demo-run/card.md` to see the checks from `manifest.json` and the fold
scores from `walk_forward_report.json`. You can also render the run as HTML.

```sh
python -m falak_ml.modelcard demo-run demo-run/card.html
```
