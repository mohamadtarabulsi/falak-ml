# Open selected models from a saved predictor

Use `PredictorStore` to inspect a [saved predictor](predictor.md) or serve
one of its candidates without loading every estimator into memory. It reads
the same archive as `Predictor.load`. Use the latter to update or refit the
predictor. A predictor with a model from your own code is saved
[with Python objects](persistence.md#save-any-model), and only
`Predictor.load(path, trusted=True)` opens that file.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from falak_ml.forecast import Predictor, PredictorStore

history = pd.DataFrame({
    "unique_id": "north",
    "ds": pd.date_range("2024-01-01", periods=84),
    "y": [30 + day % 7 for day in range(84)],
})
fitted = Predictor(2, metric="mae").fit(history, windows=2)

with TemporaryDirectory() as directory:
    path = Path(directory) / "demand.fv"
    fitted.save(path)
    with PredictorStore(path) as store:
        print(store.leaderboard())
        print(store.weights)
        print(store.predict(model="ridge"))
        assert store.persisted_models == ()

        store.persist()  # Keep just the voting candidates in memory.
        pd.testing.assert_frame_equal(store.predict(), fitted.predict())
        print(store.persisted_models)
        store.unpersist()
```

## Control memory use

Opening a store reads the manifest, training history and evaluation evidence.
You can inspect `model_names`, `weights`, `leaderboard()`, `fit_summary()` and
the validation predictions or build the future date grid without reading
estimator files. Older archives without recorded estimator names and
strategies show “Unrecorded” in those columns when opened this way.
A named prediction reads that member. The ensemble reads every voter.
Uncached members are reloaded on each use. A full evaluation can
read every member.

- `persist("ridge")` or `persist(["ridge", "extra_trees"])` caches named models.
- `persist()` caches all members with nonzero ensemble weights.
- `persist(None)` loads and checks every member. If a load fails, the previous
  cache stays intact.
- `unpersist("ridge")` drops a member. `unpersist()` clears the whole cache.
  Both operations leave the file unchanged. The return values of `persist`
  and `unpersist` list the names added or removed.

## Validation and lifetime

Use one store per worker. Keep the archive unchanged while open and use
a context manager or call `close()` to release the file and cache. The
predictor format's 1 GiB limit applies. Falak checks the manifest on open
and validates each model against the saved schema and origin when read.
A successful metadata read alone cannot establish that all models work.
Use `persist(None)` to check them before serving.

For externally stored weights, pass the trusted local recipes as
`PredictorStore(path, checkpoints=[recipe])`. The matching checkpoint and
its optional libraries are needed only when loading that member. An unused
checkpoint can stay offline. Keep the same feature release times and
calibration rules as for the original predictor.
