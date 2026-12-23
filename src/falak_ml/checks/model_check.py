# SPDX-License-Identifier: SUL-1.0
"""Checks a finished model without training or changing it."""

from collections import abc
import dataclasses
import io
import os
import pathlib
from typing import Any

import pandas as pd
from sklearn import base

from falak_ml import _folder
from falak_ml.checks import _case
from falak_ml.checks import _change_checks
from falak_ml.checks import _forecast_case
from falak_ml.checks import _models
from falak_ml.checks import _registry
from falak_ml.forecast import _exact_csv
from falak_ml.forecast import data as sources
from falak_ml.forecast import trust
from falak_ml.tables import _answers
from falak_ml.tables import _columns
from falak_ml.tables import table_predictor

_TEXT_FILES = (".csv", ".tsv", ".txt")
_TABLE_FILES = (*_TEXT_FILES, ".xlsx", ".xls", ".parquet")
_ORDER = {_registry.FAIL: 0, _registry.UNKNOWN: 1, _registry.PASS: 2}


@dataclasses.dataclass(frozen=True, eq=False)
class ModelCheck:
    """Results of the checks on one model.

    Attributes:
        table: One row per check with its name, what must hold (check),
            status (pass, fail or not checked), finding and next_step.
        task: What the model was taken to do, such as binary or forecast.
    """

    table: pd.DataFrame
    task: str

    @property
    def failures(self) -> list[str]:
        """Names of the failed checks."""
        failed = self.table["status"] == _registry.FAIL
        return self.table.loc[failed, "name"].tolist()

    @property
    def passed(self) -> bool:
        """Whether no check failed and at least one passed."""
        found = set(self.table["status"])
        return _registry.PASS in found and _registry.FAIL not in found

    def report(self) -> str:
        """Writes every finding in plain words, failures first."""
        rows = self.table.sort_values(
            "status", key=lambda column: column.map(_ORDER), kind="stable"
        )
        title = f"Model check ({self.task}): {trust.summary(self.table)}"
        return "\n".join([title, "", *trust.lines(rows)])

    def __str__(self) -> str:
        return self.report()

    def save(self, folder: str | os.PathLike) -> None:
        """Writes report.txt and checks.csv into a new folder."""
        _folder.write(
            folder, {"report.txt": self.report(), "checks.csv": self.table}
        )


def _names(value: str | abc.Sequence[str] | None) -> tuple[str, ...]:
    """Accepts one column name or several."""
    if value is None:
        return ()
    return (value,) if isinstance(value, str) else tuple(value)


def _loaded(
    data: Any, plain: bool, target: str | None = None
) -> pd.DataFrame | None:
    """Reads a table the way the model's training probably did."""
    if data is None:
        return None
    path = isinstance(data, (str, os.PathLike))
    frame = sources.read_data(data).reset_index(drop=True)
    if path and not plain and str(data).lower().endswith(_TEXT_FILES):
        # Finds the separator and encoding first, then types as pandas does.
        typed = io.StringIO(frame.to_csv(index=False))
        return _exact_csv.read(typed)
    if not path and not plain:
        return frame
    # Falak reads text in memory and in files alike.
    return _columns.convert(frame, _names(target))


def _opened(model: Any, trusted: bool) -> Any:
    """Opens a path to a model or to a table of predictions."""
    if not isinstance(model, (str, os.PathLike)):
        return model
    if pathlib.Path(model).suffix.lower() in _TABLE_FILES:
        return _loaded(model, False)
    return _models.load(model, trusted)


def _table_task(model: Any, subject, values: pd.Series) -> str:
    """Tells classes from numbers by the model first, then by the answers."""
    if subject.labels:
        return "binary" if len(subject.labels) == 2 else "multiclass"
    if getattr(model, "task", None) in _registry.TABLES:
        return model.task
    if isinstance(model, base.BaseEstimator) and base.is_regressor(model):
        return "regression"
    # pylint: disable-next=protected-access
    return _answers._detect(values.dropna())


def _task(model: Any, data: pd.DataFrame, target: str | None) -> str | None:
    """Recognizes forecasts and tasks from other packages."""
    named = getattr(model, "check_task", None)
    if named is not None:
        return named
    if _models.forecasts(model):
        return _registry.FORECAST
    if target is None and {"ds", "y"}.issubset(data.columns):
        return _registry.FORECAST
    return None


def _run(check, case: _case.Case) -> dict:
    """Runs one check and keeps going if the model breaks it."""
    try:
        found = check.run(case)
    except Exception as error:  # pylint: disable=broad-exception-caught
        # A finished model can fail in any way. The other checks still count.
        found = _registry.unknown(
            f"The check stopped with {type(error).__name__}: "
            f"{_change_checks.reason(error)}",
            "Solve this error, then run the check again.",
        )
    return {
        "name": check.name,
        "check": check.title,
        "status": found.status,
        "finding": found.text,
        "next_step": found.next_step,
    }


def check_model(
    model: Any,
    data: sources.DataSource,
    target: str | None = None,
    *,
    task: str | None = None,
    training: sources.DataSource | None = None,
    checks: abc.Sequence[str] | None = None,
    inputs: abc.Sequence[str] | None = None,
    group: str | abc.Sequence[str] | None = None,
    key: str | None = None,
    time: str | None = None,
    irrelevant: str | abc.Sequence[str] | None = None,
    level: float = 0.8,
    slowest: float = 1.0,
    horizon: int | None = None,
    windows: int = 12,
    freq: str | None = None,
    known: abc.Sequence[str] = (),
    trusted: bool = False,
    options: abc.Mapping[str, Any] | None = None,
) -> ModelCheck:
    """Runs checks on a finished model and never trains or changes it.

    Args:
        model: A fitted model with predict or predict_proba, a function that
            takes a table and returns one answer per row, a model saved by
            Falak ML, joblib or pickle, an ONNX forecaster from
            forecast.export_onnx, or predictions with one row per row of
            data. For forecasts, a function that takes the history (and the
            future dates if it has a second argument) and returns forecasts,
            or a fitted forecast.Predictor.
        data: Rows with answers that the model has not been trained on. For
            forecasts, the history with ds, y and unique_id for several
            items.
        target: Column with the answers.
        task: binary, multiclass, regression, forecast or a registered task.
            Found from the model and the answers by default.
        training: Rows that the model was trained on, to look for overlaps.
        checks: Names from falak_ml.checks.checks(). Every check for the task
            by default.
        inputs: Columns to pass to the model, in its order. The names stored
            in the model by default, or else every column but the target.
        group: Columns whose groups must all do well, such as region.
            Columns with a few categories by default.
        key: Column that says who or what a row is about, such as customer.
            Rows of one customer count as one piece of evidence.
        time: Column with the date of each row.
        irrelevant: Columns that must not matter, such as a file name.
        level: Share of outcomes that the model's ranges claim to hold.
        slowest: Most seconds that one answer may take.
        horizon: Periods to forecast. One season, at most 14, by default.
        windows: Past dates from which forecasts are replayed.
        freq: Spacing of the forecast dates, such as D, W or MS.
        known: Forecast inputs that are planned ahead, such as price.
        trusted: Confirms that you trust the author of a saved model. Opening
            joblib, pickle and object files runs code from the file.
        options: Extra settings for registered checks.

    Returns:
        One line per check, with report(), table, failures and save(folder).

    Raises:
        ValueError: The model, the columns or the task don't fit together.
    """
    model = _opened(model, trusted)
    falak = isinstance(model, table_predictor.TablePredictor)
    falak |= hasattr(model, "check_task")
    table = _loaded(data, falak or _models.forecasts(model), target)
    training = _loaded(training, falak, target)
    task = task or _task(model, table, target)
    _registry.load([task])
    options = dict(options or {})
    settings = _case.Settings(
        *(_names(group), key, time, _names(irrelevant), level, slowest),
        inputs=_names(inputs),
    )
    if task == _registry.FORECAST:
        case = _forecast_case.prepare(
            model,
            table,
            _forecast_case.Plan(
                horizon, windows, freq, tuple(known), level, slowest
            ),
            training,
            options,
        )
    elif task in _registry.PREPARE:
        case = _registry.PREPARE[task](
            model, table, training, settings, options
        )
    elif task is None or task in _registry.TABLES:
        case = _table_case(
            model, table, target, task, training, inputs, settings, options
        )
    else:
        case = _case.Case(
            model, _registry.known(task), table, target, training, options
        )
    chosen = _registry.select(checks, case.task)
    if isinstance(case, (_case.TableCase, _forecast_case.ForecastCase)):
        _answered(case)
    lines = [_run(item, case) for item in chosen]
    return ModelCheck(pd.DataFrame(lines), case.task)


def _answered(case: _case.TableCase | _forecast_case.ForecastCase) -> None:
    """Stops with one clear message if the model can't answer at all."""
    try:
        _ = case.outputs
    except Exception as error:
        # The model is the user's own, so any error can come out of it.
        raise ValueError(
            f"The model stopped with {type(error).__name__}: "
            f"{_change_checks.reason(error)}. Check that the data has the "
            "inputs it was trained on"
        ) from error


def _table_case(
    model, table, target, task, training, inputs, settings, options
) -> _case.TableCase:
    """Prepares a model that answers row by row."""
    if target is None:
        raise ValueError(
            'Name the column with the answers, such as target="price". '
            "Forecasts need the columns ds and y instead"
        )
    if target not in table:
        raise ValueError(
            f"No column {target!r}. The table has {list(table.columns)}"
        )
    subject = _models.stored(model) or _models.wrap(model, settings.level)
    case = _case.table_case(
        model,
        subject,
        task or _table_task(model, subject, table[target]),
        table,
        target,
        training,
        inputs,
        settings,
        options,
    )
    if settings.time is not None:
        _ = case.moments  # Stops here at a column without dates.
    return case
