# Install Falak ML

Use Python 3.11 or later. Choose the install that matches your workflow.

| What you want to run | Where to start |
| --- | --- |
| Leakage checks, walk-forward splits and model cards | `python -m pip install falak-ml` |
| [Train a classifier from CSV](training.md) | `python -m pip install 'falak-ml[train]'` |
| [Predictor](predictor.md) and the [forecasting models](forecast-catalog.md) | `python -m pip install 'falak-ml[forecast]'` |

Check a forecasting install on the
[sample data](../examples/daily.csv).

```sh
curl --no-clobber -fsSLO https://raw.githubusercontent.com/mohamadtarabulsi/falak-ml/main/examples/daily.csv
```

```python
from falak_ml import forecast

sales = forecast.Predictor(horizon=7, freq="D").fit(
    "daily.csv", windows=(3, 2)
)
print(sales.leaderboard()[["model", "mae", "n_misses"]])
```

## Install from GitHub

Clone the repository to use changes made since the last release or run
the guides from one directory. Use a fresh environment with Git installed.

```sh
git clone --depth 1 https://github.com/mohamadtarabulsi/falak-ml.git
cd falak-ml
python -m pip install '.[forecast]'
```

## Choose extras

Add an extra to the package name, as in
`python -m pip install 'falak-ml[columnar]'`. Combine extras with
commas, for example `'falak-ml[columnar,diagnostics]'`. Guides that
use `'.[columnar]'` install the same extra from a cloned repository.
Each extra below pulls in the forecasting dependencies.

| Workflow | Extras to choose from |
| --- | --- |
| [CSV, pandas and custom models](forecast-panel.md) | `forecast` |
| [Parquet, Arrow and Polars](input.md#parquet-arrow-and-polars) or [xarray](components.md) | `columnar` or `xarray` |
| [Holiday calendars](events.md) or [diagnostic plots](diagnostics.md) | `holidays` or `diagnostics` |
| [Prophet and TBATS](classical.md) or [StatsForecast models](statsforecast-models.md) | `prophet`, `tbats` or `statsforecast` |
| [Neural forecasting](neural.md) | `forecast` and a separate PyTorch install for your hardware |
| [NeuralForecast architectures](neuralforecast-models.md) | `neuralforecast` |
| [Chronos](chronos.md), [TimesFM](timesfm.md) or [TimesFM 3](timesfm3.md) | `chronos`, `timesfm` or `timesfm3` |
| [PatchTSTFM](patchtstfm.md), [T0](t0.md) or [TiRex](tirex.md) | `patchtstfm`, `t0`, `tirex` or `tirex2` |
| [Toto](toto1.md) or [Toto 2](toto.md) | `toto1` or `toto` (Toto 2 requires Python 3.12+) |
| [Independent series](independent.md) or [pooled training with Dask](forecast-pooled.md) | `distributed` or `pooled` |
| [Polars, Dask and Optuna](polars-search.md) | `platform` |
| [Ray](ray-pooled.md) or [Spark](spark-pooled.md) | `ray` or `spark` (Spark also needs Java) |
| [Tables without dates](tables.md) | `tables`, or `table-models` for pretrained models |
| [Export a network](onnx.md) or [track experiments](mlflow.md) | `onnx` or `mlflow` |

Some workflows need a separate model package, checkpoint or external
runtime. The linked guides list the requirements and show how to run each
example. See [the project metadata](../pyproject.toml) for version ranges.
