# Resume a forecasting search

Keep a record of Optuna trials across processes with the `platform` extra.
Use a stable study name for each version of the validation problem. This
example uses a temporary SQLite database for one writer. Use a persistent
path to resume on a later day.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import optuna
import pandas as pd

from falak_ml import forecast

data = pd.DataFrame({
    "unique_id": "shop",
    "ds": pd.date_range("2025-01-01", periods=70),
    "y": range(70),
})
search = forecast.auto_search("ridge", differences=False, sampler="tpe")

# Optuna still holds the file at the end, and Windows can't delete it then.
with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    storage = f"sqlite:///{Path(folder) / 'search.db'}"
    options = dict(
        horizon=2, windows=2, holdout=2, trials=2, suggest=search,
        storage=storage, study_name="sales-v1",
    )
    first = forecast.tune(data, **options)
    resumed = forecast.tune(data, **options, resume=True)

    study = optuna.load_study(storage=storage, study_name="sales-v1::ridge")
    assert len(study.trials) == 3
    assert resumed.parameters["trial-1"] == first.best_params
    print(resumed.validation)
```

The second call spends one evaluation replaying the previous winner and
one on a new trial. Only the new trial enters the database. Inspect
`study.trials` for the full search log. The returned validation leaderboard,
model names and parameters describe the current call. Use the same arguments
with [tune_predictor](predictor-tuning.md) to resume model selection before
fitting and calibrating a fresh predictor.

## How study reuse works

- Provide both `storage` and `study_name`. Storage accepts an Optuna URL or
  storage object. Use a trusted database. An existing study raises by
  default. With `resume=True`, missing studies are created.
- Use an Optuna proposal callback or `auto_search(..., sampler="tpe")`.
  A callback uses the supplied name. Each family in an automatic search
  receives its own study named `study_name::family`.
- `trials` limits total evaluations for this call. The first turn of each
  family checks its best completed configuration using the original trial
  number and fixed parameters. A changed parameter set or score aborts the
  search. To explore further, budget more trials than returning families.
  Patience or time limits can still end the call early.
- Fresh samples use the prior trials and a new sampler. For zero-based
  family index `i` among `n` families with `count` stored records in that
  study, the seed is `(seed + i + count * n) % 2**32`. Splitting a search
  changes its random sequence. Only new trials invoke `on_trial`.
- Incomplete runs may leave running records. They cannot win. Resolve any
  queued trials before resuming. Avoid simultaneous writers for this API.

## Keep comparisons valid

Falak checks validation data, model settings, scoring choices and seeds.
For `tune`, held-out labels and labels still unavailable at the selection
cutoff are excluded from the data fingerprint. Known future inputs used
by overlapping validation windows count. For `tune_predictor`, selection
precedes calibration. Reserve a fresh final evaluation period if you use a
holdout result to revise the search.

Keep callbacks deterministic and restrict proposals to the trial number
and suggested values so they can run with Optuna's `FixedTrial`. Falak
checks callable names and available source text. A replay cannot detect
every change to closures, global state, data sources or library versions.
Choose a new study name for such changes, including changes to your
custom loss, estimator or search space.
