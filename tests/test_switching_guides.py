# SPDX-License-Identifier: SUL-1.0
"""Run the guides for people who come from another forecasting library."""

import ast
from collections.abc import Iterator
import contextlib
import functools
from inspect import ismodule
import io
from pathlib import Path
import re
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_ROOT = Path(__file__).resolve().parents[1]
_OTHERS = re.compile(r"^from (darts|mlforecast|autogluon)\b", re.MULTILINE)

# Public class names of darts.models in Darts 0.48.1.
_DARTS = """
ARIMA AutoARIMA AutoCES AutoETS AutoMFLES AutoTBATS AutoTheta BlockRNNModel
CatBoostClassifierModel CatBoostModel Chronos2Model ConformalNaiveModel
ConformalQRModel Croston DLinearModel EnsembleModel ExponentialSmoothing FFT
FourTheta GaussianProcessFilter GlobalNaiveAggregate GlobalNaiveDrift
GlobalNaiveSeasonal KalmanFilter KalmanForecaster LightGBMClassifierModel
LightGBMModel LinearRegressionModel MovingAverageFilter MultivariateModel
NBEATSModel NHiTSModel NLinearModel NaiveDrift NaiveEnsembleModel NaiveMean
NaiveMovingAverage NaiveSeasonal NeuralForecastModel PatchTSTFMModel Prophet
RNNModel RandomForest RandomForestModel RegressionEnsembleModel RegressionModel
SKLearnClassifierModel SKLearnModel StatsForecastModel T0Model TBATS TCNModel
TFTModel TSMixerModel Theta TiDEModel TiRex2Model TiRexModel TimesFM2p5Model
TimesFM3Model TransformerModel VARIMA XGBClassifierModel XGBModel
"""
# Public class names of MLForecast 1.1.0 and its modules.
_MLFORECAST = """
AutoCatboost AutoDifferences AutoElasticNet AutoLasso AutoLightGBM
AutoLinearRegression AutoMLForecast AutoModel AutoRandomForest AutoRidge
AutoSeasonalDifferences AutoSeasonalityAndDifferences AutoXGBoost
BaseTargetTransform Combine DaskLGBMForecast DaskXGBForecast Differences
DistributedMLForecast ExpandingMax ExpandingMean ExpandingMin
ExpandingQuantile ExpandingStd ExponentiallyWeightedMean
GlobalSklearnTransformer Lag LightGBMCV LocalBoxCox LocalMinMaxScaler
LocalRobustScaler LocalStandardScaler LookupLag MLForecast Offset
PredictionIntervals RayLGBMForecast RayXGBForecast RollingMax RollingMean
RollingMin RollingQuantile RollingStd SaveFeatures SeasonalRollingMax
SeasonalRollingMean SeasonalRollingMin SeasonalRollingQuantile
SeasonalRollingStd SparkLGBMForecast SparkXGBForecast TransferConformal
"""
# Model, ensemble and preset names of autogluon.timeseries 1.6.4.
_AUTOGLUON = """
ADIDA ARIMA AutoARIMA AutoCES AutoETS Average Chronos Chronos2 Croston DLinear
DeepAR DirectTabular DynamicOptimizedTheta ETS GreedyEnsemble IMAPA
LinearStackerEnsemble MedianEnsemble NPTS Naive PatchTST PerItemGreedyEnsemble
PerQuantileTabularEnsemble PerStepTabular PerformanceWeightedEnsemble
RecursiveTabular SeasonalAverage SeasonalNaive SimpleAverageEnsemble
SimpleFeedForward TabularEnsemble TemporalFusionTransformer Theta TiDE Toto
Toto2 WaveNet WeightedEnsemble Zero best_quality bolt_base bolt_mini
bolt_small bolt_tiny chronos2 chronos2_ensemble chronos2_small
experimental_quality high_quality medium_quality
"""
_NAMES = {
    "from-darts.md": _DARTS,
    "from-mlforecast.md": _MLFORECAST,
    "from-autogluon.md": _AUTOGLUON,
}

# These would download weights or take seconds, so the test only builds them.
_BUILD_ONLY = re.compile(
    r"_model\((sf.AutoTBATS|.TiDE|\)|acknowledge)|.(amazon|Datadog)/"
)

# What to do with the object in a column, and the rows for two series.
_RUN = {
    "Falak model": (forecast.predict, 14),
    "Falak ranges": (forecast.probabilistic, 42),
}


class _Block(NamedTuple):
    """Python code of a guide and the output printed below it."""

    code: str
    output: str | None


class _Row(NamedTuple):
    """Code in a table: its column, the first cell of the row and itself."""

    kind: str
    names: str
    code: str


def _spans(cell: str) -> list[str]:
    """Returns the code spans of a table cell."""
    return re.findall(r"`([^`]+)`", cell)


@functools.lru_cache
def _read(page: str) -> tuple[list[_Block], list[_Row]]:
    """Splits a guide into its own Python blocks and its table cells."""
    text = (_ROOT / "docs" / page).read_text(encoding="utf-8")
    blocks = [
        _Block(code, output or None)
        for code, output in re.findall(
            r"```python\n(.*?)```\n(?:\n```text\n(.*?)```\n)?", text, re.DOTALL
        )
        if not _OTHERS.search(code)
    ]
    rows, header = [], []
    for line in re.sub(r"```.*?```", "", text, flags=re.DOTALL).splitlines():
        cells = [cell.strip() for cell in line.strip("|").split(" | ")]
        if not line.startswith("|"):
            header = []
        elif not header:
            header = cells
        elif not line.startswith("| ---"):
            for kind, cell in zip(header[1:], cells[1:]):
                code = _spans(cell) if kind.startswith("Falak ") else []
                rows.append(_Row(kind, cells[0], code[0] if code else ""))
    return blocks, rows


@functools.lru_cache
def _names(page: str) -> tuple[dict[str, Any], set[str]]:
    """Runs the blocks of a guide and notes the names of missing packages."""
    names: dict[str, Any] = {}
    missing: set[str] = set()
    with contextlib.redirect_stdout(io.StringIO()):
        for step in ast.parse("".join(b.code for b in _read(page)[0])).body:
            used = {n.id for n in ast.walk(step) if isinstance(n, ast.Name)}
            if used & missing:
                missing |= {n for n in used if not ismodule(names.get(n))}
                continue
            try:
                _execute(ast.Module([step], []), names)
            except ImportError as error:
                _check_import(error)
                missing.update(a.asname or a.name for a in step.names)
    return names, missing


def _check_import(error: ImportError) -> None:
    """Raises an error about Falak itself, not about an optional package."""
    if "falak_ml" in str(error):
        raise error


@contextlib.contextmanager
def _optional(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Runs code in the repository and skips it without its package."""
    monkeypatch.chdir(_ROOT)
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")  # threads of LightGBM
    try:
        yield
    except ImportError as error:
        _check_import(error)
        pytest.skip(str(error))


def _execute(code: str | ast.Module, names: dict[str, Any]) -> None:
    """Runs code of a guide in this repository."""
    exec(compile(code, "guide", "exec"), names)  # pylint: disable=exec-used


def _check_table(table: Any) -> None:
    """Checks that a pandas or Polars result holds complete forecasts."""
    assert len(table)
    for column in {"prediction", "probability"} & set(table.columns):
        assert not pd.isna(np.asarray(table[column])).any()


_ROWS = [
    pytest.param(page, row, id=f"{page[5:-3]}-{row.names[:40]}")
    for page in _NAMES
    for row in _read(page)[1]
    if row.code
]


@pytest.mark.parametrize("page", [*_NAMES, "n4sid.md"])
def test_blocks_print_what_the_guide_shows(
    page: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs the example of a guide and compares the printed output."""
    names: dict[str, Any] = {"forecast": forecast}
    shown = [block for block in _read(page)[0] if block.output]
    assert shown
    for block in shown:
        printed = io.StringIO()
        with _optional(monkeypatch), contextlib.redirect_stdout(printed):
            _execute(block.code, names)
        lines = [line.rstrip() for line in printed.getvalue().splitlines()]
        assert lines == block.output.splitlines()


@pytest.mark.parametrize("page", _NAMES)
def test_every_model_of_the_library_has_a_row(page: str) -> None:
    """Compares the first columns with the class names of that library."""
    listed = {
        re.match(r"[\w-]+", span)[0]
        for row in _read(page)[1]
        for span in _spans(row.names)
        if re.match(r"[\w-]+", span)
    }
    assert sorted(set(_NAMES[page].split()) - listed) == []


@pytest.mark.filterwarnings("ignore:possible convergence problem")
@pytest.mark.parametrize("page, row", _ROWS)
def test_each_cell_runs(
    page: str, row: _Row, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Builds the object of each cell and forecasts two short series."""
    with _optional(monkeypatch):
        names, missing = _names(page)
        if absent := missing & set(re.findall(r"\w+", row.code)):
            pytest.skip(f"Not installed: {absent}")
        result = eval(row.code, dict(names))  # pylint: disable=eval-used
        if row.kind in _RUN and not _BUILD_ONLY.search(row.code):
            method, count = _RUN[row.kind]
            result = method(names["sales"], {"m": result}, horizon=7)
            assert len(result) == count
        elif row.code.startswith("fit(") and hasattr(result, "predict"):
            result = result.predict()
    assert result is not None
    if hasattr(result, "columns") and hasattr(result, "shape"):
        _check_table(result)
