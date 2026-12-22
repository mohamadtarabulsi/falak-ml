# Explain a walk-forward evaluation

Use the labeled development sample for this analysis. Keep the final
holdout separate while deciding which features to retain. Install the
[training extra](training.md) first.

```sh
mkdir -p local
python -m falak_ml train examples/observations.csv \
  --features signal activity --block-size 3 --report local/validation.html \
  --record local/run.json
```

Open the HTML file locally. The first table shows held-out loss and the
training-only baseline for each test window. The second ranks features by
the increase in loss after removing each one. The example has 56 forecasts
in eight windows. The aggregate weights every forecast equally, so a large
fold contributes more than a small one.

## Python API

```python
from pathlib import Path

from falak_ml import dataset, reporting

data = dataset.read_csv(
    Path("examples/observations.csv"), features=("signal", "activity")
)
report = reporting.analyze(data, block_size=3)
for feature, increase in report.importance:
    print(feature, f"{increase:+.6f}")
Path("validation.html").write_text(report.html(), encoding="utf-8")
```

## What changes when a column is removed?

For each input $j$, repeat the entire evaluation with the same splits
and a fresh fit on all remaining columns in every training window. Report
$L_{-j}-L$, where $L$ is the full model's mean Brier loss for binary
classification or mean absolute error for regression. If only one feature
is present, the reduced model is the training-only baseline.

A positive value means omission hurt performance. A negative value means
the reduced model performed better on those folds. Correlated inputs may
substitute for one another. Neither sign identifies causality. The method
requires up to one additional evaluation per column. Use estimators that
can accept a reduced schema and fix random seeds for fair comparisons.

An optional [paired block interval](selection.md) measures the difference
between the full model and its baseline. It does not measure uncertainty
in each feature ranking. Choose block length in distinct test timestamps,
allow for dependence and repeat with different lengths.

The page embeds its styles, works offline and contains no raw observations,
external requests or executable code. It includes feature names, aggregate
metrics and run fingerprints. Review these before sharing the file.
