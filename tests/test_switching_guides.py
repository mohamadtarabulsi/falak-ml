# SPDX-License-Identifier: SUL-1.0
"""Run the guides for people who come from another forecasting library."""

import ast
import contextlib
import functools
import io
from pathlib import Path
import re
from typing import Any, NamedTuple

import numpy as np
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
_NAMES = {"from-darts.md": _DARTS, "from-mlforecast.md": _MLFORECAST}

# These would download weights or take seconds, so the test only builds them.
_BUILD_ONLY = re.compile(
    r"_model\((sf.AutoTBATS|.TiDE|\)|acknowledge|.amazon/)"
)


class _Block(NamedTuple):
    """Python code of a guide and the output printed below it."""

    code: str
    output: str | None


class _Row(NamedTuple):
    """One table row: name of the second column, first cell and code."""

    kind: str
    names: str
    code: str


def _spans(cell: str) -> list[str]:
    """Returns the code spans of a table cell."""
    return re.findall(r"`([^`]+)`", cell)


@functools.lru_cache
def _read(page: str) -> tuple[list[_Block], list[_Row]]:
    """Splits a guide into its own Python blocks and its rows with code."""
    text = (_ROOT / "docs" / page).read_text(encoding="utf-8")
    blocks = [
        _Block(code, output or None)
        for code, output in re.findall(
            r"```python\n(.*?)```\n(?:\n```text\n(.*?)```\n)?", text, re.DOTALL
        )
        if not _OTHERS.search(code)
    ]
    rows, kind = [], ""
    for line in re.sub(r"```.*?```", "", text, flags=re.DOTALL).splitlines():
        cells = [cell.strip() for cell in line.strip("|").split(" | ")]
        if not line.startswith("|") or line.startswith("| ---"):
            kind = kind if line.startswith("|") else ""
        elif not kind:
            kind = cells[1]
        else:
            code = _spans(cells[1])
            rows.append(_Row(kind, cells[0], code[0] if code else ""))
    return blocks, rows


@functools.lru_cache
def _names(page: str) -> tuple[dict[str, Any], set[str]]:
    """Runs the blocks of a guide and notes the names of missing packages."""
    names: dict[str, Any] = {}
    missing: set[str] = set()
    for block in _read(page)[0]:
        with contextlib.redirect_stdout(io.StringIO()):
            for step in ast.parse(block.code).body:
                try:
                    _execute(ast.Module([step], []), names)
                except ImportError:
                    missing.update(a.asname or a.name for a in step.names)
    return names, missing


def _open(page: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prepares for the code of a guide or skips it without its package."""
    monkeypatch.chdir(_ROOT)
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")  # threads of LightGBM
    if page == "from-mlforecast.md":
        pytest.importorskip("polars")


def _execute(code: str | ast.Module, names: dict[str, Any]) -> None:
    """Runs code of a guide in this repository."""
    exec(compile(code, "guide", "exec"), names)  # pylint: disable=exec-used


def _check_table(table: Any) -> None:
    """Checks that a pandas or Polars result holds complete forecasts."""
    assert len(table)
    for column in {"prediction", "probability"} & set(table.columns):
        assert np.isfinite(np.asarray(table[column], dtype=float)).all()


_ROWS = [
    pytest.param(page, row, id=f"{page[5:-3]}-{row.names[:40]}")
    for page in _NAMES
    for row in _read(page)[1]
    if row.code and row.kind.startswith("Falak ")
]


@pytest.mark.parametrize("page", [*_NAMES, "n4sid.md"])
def test_blocks_print_what_the_guide_shows(
    page: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs the example of a guide and compares the printed output."""
    _open(page, monkeypatch)
    names: dict[str, Any] = {"forecast": forecast}
    shown = [block for block in _read(page)[0] if block.output]
    assert shown
    for block in shown:
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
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


@pytest.mark.parametrize("page, row", _ROWS)
def test_each_cell_runs(
    page: str, row: _Row, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Builds the object of each cell and forecasts two short series."""
    _open(page, monkeypatch)
    names, missing = _names(page)
    if absent := missing & set(re.findall(r"\w+", row.code)):
        pytest.skip(f"Not installed: {absent}")
    try:
        result = eval(row.code, dict(names))  # pylint: disable=eval-used
        if row.kind == "Falak model" and not _BUILD_ONLY.search(row.code):
            result = forecast.predict(names["sales"], {"m": result}, horizon=7)
            assert len(result) == 14
        elif row.code.startswith("fit(") and hasattr(result, "predict"):
            result = result.predict()
    except ImportError as error:
        if "falak_ml" in str(error):
            raise
        pytest.skip(str(error))
    assert result is not None
    if hasattr(result, "columns"):
        _check_table(result)
