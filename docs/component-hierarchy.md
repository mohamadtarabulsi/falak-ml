# Save a sales hierarchy with paired paths

A store can belong to a region and a sales channel. Keep a single copy of the
sales draws and describe both dimensions in the same graph. Every underlying
sale contributes exactly once to the company total.

```python
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from falak_ml.forecast import ComponentHierarchy, Components

dates = pd.date_range("2026-01-01", periods=2)
sales = Components(
    [
        [[7, 3], [3, 7], [6, 2], [1, 4]],
        [[2, 6], [8, 4], [3, 1], [2, 6]],
    ],
    dates=dates,
    components=["east shop", "east web", "west shop", "west web"],
    available_at=np.column_stack(
        [dates, dates + pd.Timedelta(hours=6), dates, dates]
    ),
)
business = ComponentHierarchy(
    sales,
    {
        "east shop": ["east", "shop"],
        "east web": ["east", "web"],
        "west shop": ["west", "shop"],
        "west web": ["west", "web"],
        "east": "company",
        "west": "company",
        "shop": "company",
        "web": "company",
    },
    metadata={"unit": "orders", "revision": 3},
)
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "orders.fvc"
    business.save(path)
    restored = ComponentHierarchy.load(path)

totals = restored.rollup()
assert restored.top == "company"
assert restored.metadata["unit"] == "orders"
assert restored.groups["shop"] == ("east shop", "west shop")
assert totals.available_at["company"].iloc[0].hour == 6
assert totals.available_at["shop"].iloc[0].hour == 0
np.testing.assert_array_equal(
    totals.to_array()[:, totals.components.index("east")], 10
)
print(restored.summation_matrix())
```

The axes are date, component and sample. Each column of samples describes a
shared scenario. If east shop sells seven orders, east web sells three on the
first day. In the second scenario these amounts reverse. The east total stays
at ten. Compute quantiles **after** summing the draws to preserve that
relationship. If samples were generated independently, the graph cannot
recover missing dependence.

Each total receives the latest release of its own contributing leaves.
Restrict observations to the desired forecast cutoff before fitting a model.
Use `restored.select(start=..., end=..., samples=[1])` to select whole dates
or samples while retaining the graph. To remove components, construct a new
graph with the remaining leaves.

## Moving between representations

- `bottom` returns the original leaf grid. `rollup()` appends aggregates in
  first parent appearance order. Its values equal the product of
  `summation_matrix().to_numpy()` with each date's leaf matrix.
- `parents` retains the direct links. `groups` gives the distinct leaves in
  each aggregate for `aggregate_samples(frame, restored.groups)` and other
  [hierarchical forecasting](hierarchy.md) functions. Supply leaf rows only.
- Supply every non-root component as a key, with one parent or an ordered
  list of distinct parents. The graph must be acyclic with one root and
  exactly the leaf labels in the bottom grid.
- If leaves have static attributes, supply a `total_static` DataFrame indexed
  by all aggregate names with matching columns and dtypes. Metadata is a
  separate dictionary of finite JSON values with string keys.
- The archive stores one copy of each leaf, validates its checksum and
  reconstructs totals from the graph. Use `ComponentHierarchy.load` for this
  format. `Components.load` rejects graph archives to avoid silently dropping
  relationships.

The summation routine adapts the
[Darts 0.48.1 reconciliation code](https://github.com/unit8co/darts/blob/dcdde2414f07f13b3bbb095428d9c6cc41492588/darts/dataprocessing/transformers/reconciliation.py).
It traverses ancestors iteratively, skips repeated paths to a parent and
materializes a dense matrix only when requested.
