# Check a forecast recipe before training

Use `forecast.model_capabilities(name, **options)` with the settings you plan
to pass to `forecast.model`. The result is an immutable `ModelCapabilities`
record. Looking up defaults does not train a model, open a checkpoint,
download weights or accept license terms.

## Size the first fold

Suppose the last released target is one step behind the forecast origin.
A three-step forecast must first cross that gap. A direct regression with a
14-step lag needs at least 18 released observations to construct a training
row at the longest lead.

```python
from falak_ml import forecast

options = {"strategy": "direct", "lags": (1, 7, 14)}
info = forecast.model_capabilities("ridge", **options)
assert info.lookback == 14
assert info.minimum_history(horizon=3, bridge=1) == 18
info.validate(
    history=90,
    horizon=3,
    bridge=1,
    known=True,
    past=True,
    predictor=True,
    persistence=True,
)
recipe = forecast.model("ridge", **options)
```

Call `validate` explicitly before fitting. It raises `ValueError` for an
unsupported request or a count outside a known bound. Pass the shortest
released history per series at the first cutoff and the largest scored lead.
For a sparse horizon such as `[1, 7, 14]`, pass `horizon=14`. Count any
unreleased steps separately in `bridge`.

`minimum_history` returns a structural lower bound or `None` where no bound
is encoded. Estimators, extra covariates, missing data and calibration can
require more rows. It excludes the rows you reserve for scoring. The fit
still checks the actual timestamps, releases, input values and model settings.

## Find compatible candidates

```python
from falak_ml import forecast

for name in forecast.model_names():
    info = forecast.model_capabilities(name)
    if info.predictor and info.sample_weight and info.persistence:
        print(name, info.extra, info.packages)
```

The query covers every [catalog name](forecast-catalog.md) plus the
standalone factories `mfles`, `sarimax`, `varmax`, `state_space_arima` and
`state_space_varima`. Use the corresponding factory for those five. Custom
callables and arbitrary external estimators need their own checks.

| Fields | Interpretation |
| --- | --- |
| `extra`, `packages` | Install the named extra and any additional packages. The lookup does not test the installed environment. |
| `known`, `requires_known` | The configuration consumes future numeric inputs or requires them. Pass `known=False` to check a design without these inputs. |
| `past`, `static`, `categorical`, `sample_weight`, `known_by_horizon` | An appropriate training API supports the indicated feature. A model that ignores an input has a false flag. |
| `joint`, `min_series`, `max_series` | Whether targets interact in the configured model and any dimension bounds. Supply `n_series` to check those bounds. |
| `predictor`, `persistence`, `refit` | Whether a [Predictor](predictor.md) accepts the recipe, can store the member as numbers and settings, and must re-estimate the model at prediction. |
| `samples`, `quantiles`, `finetune` | Names of related public functions, or `None`. Each has its own arguments and input requirements. |
| `restricted`, `notes` | License acknowledgement and additional limits such as checkpoint-specific context lengths. |

For a mixed Predictor, check each candidate individually. A local baseline
can accompany a regression and ignore its extra feature columns. Request
`known=True` when the member must actually consume those features.
Local candidates other than the count models reject `known_by_horizon` and
`sample_weight`. A fitted regression with a custom Python lag transform is
saved [as a Python object](persistence.md#save-any-model).
A recursive regression with observed-only features needs a single lead
including any bridge. Use a direct or stacked strategy for longer horizons.

The `knn`, `huber`, `svr`, `boosting` and `hist_boosting` catalog defaults
can all be saved in a data-only [forecast archive](persistence.md). Settings affect
this flag. For instance, `forecast.model_capabilities("knn",
estimator_kwargs={"metric": "cosine"}).persistence` is false because
the loader only reconstructs selected neighbor metrics.

## Find a probabilistic companion

```python
from falak_ml import forecast

options = {"context": 14, "block_size": 3, "likelihood": "student_t"}
info = forecast.model_capabilities("gru", **options)
info.validate(history=90, samples=True, quantiles=True)
assert info.samples == "neural_samples"
recipe = forecast.model("gru", **options)
paths = forecast.neural_samples(recipe, num_samples=200, seed=17)
```

Point recipes still return point forecasts. See the
[neural likelihoods](neural-likelihoods.md) and
[state-space](state-space.md) examples for ways to generate paths and
quantiles. A pooled network shares parameters across series. To learn
dependencies across target channels, see [joint networks](joint-neural.md).

Call `validate(horizon=..., bridge=...)` with the release delay included
only in `bridge`. For a shifted neural model, both must fit in one output
block. The minimum training history also includes the shift and every
validation block. Shifted models currently run through the neural API.

## Use weights from outside the package

The `pretrained` model ships with the package. Chronos, PatchTST-FM, T0,
TimesFM, TimesFM 3, TiRex, TiRex-2, Toto and Toto 1 read external weights.
All of them work in a [Predictor](predictor.md). A plain recipe such as
`forecast.model("chronos")` does not say which weights it read, so an archive
cannot store it. Name the weights in the recipe instead:

| Field | Function | What the archive keeps |
| --- | --- | --- |
| `published_checkpoint` | [`hub_model`](checkpoints.md#use-a-published-model) for a model ID. `None` for TimesFM, TimesFM 3 and TiRex. | The ID, commit and options |
| `local_checkpoint` | [`checkpoint_model`](checkpoints.md#save-a-predictor-that-uses-local-model-weights) for a folder on your disk, including weights you tuned. Pass the same recipe to `Predictor.load`. | The SHA-256 digests of the files and the options |

`persistence` is true for all nine, given one of these recipes. The archive
never contains the weights. The lookup never opens a checkpoint or downloads
anything.

```python
info = forecast.model_capabilities("chronos")
info.validate(predictor=True, persistence=True)
assert info.published_checkpoint == "hub_model"
assert info.local_checkpoint == "checkpoint_model"
```

Forests estimate direct and stacked quantiles with `forest_quantiles`.
Use `forest_samples` for recursive paths. Local ARIMA and NPTS provide
both sampling and quantile functions. For Holt-Winters and Prophet,
the quantile entry points summarize simulated paths.
