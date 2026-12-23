# SPDX-License-Identifier: SUL-1.0
"""Collect what a spreadsheet report shows from any kind of forecast."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _messy_text
from falak_ml.forecast import _plain_words as plain
from falak_ml.forecast import _predictor_calibration as calibration
from falak_ml.forecast import _predictor_presets as presets
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import _short_series
from falak_ml.forecast import _step_labels
from falak_ml.forecast import _trust_checks as checks
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _series_ids, _timestamps
from falak_ml.forecast.predictor import Predictor

_KEYS = ["unique_id", "ds"]
VALUES = ["forecast", "low", "high"]
# Names of the same column in the tables of this library.
_ALIASES = {"prediction": "forecast", "lower": "low", "upper": "high"}
# What the automatic mode writes between the labels of one series.
_JOIN = " / "
_CHOICE = ["setting", "value", "reason"]


@dataclasses.dataclass
class Contents:
    """Tables and sentences for a report.

    Attributes:
        forecast: unique_id, ds, forecast, low and high.
        total: The same summed over the series, without unique_id.
        labels: Columns that name each series, indexed by unique_id.
        history: Past rows as unique_id, ds and y, or None.
        past: Forecasts of past dates with actual, prediction and simple, the
            value one season before, or None.
        simple: Words for that value, such as last week.
        choices: setting, value and reason, or None.
        changes: Repairs of the data, or None.
        checks: The table of a trust report, or None.
        report: Lines written by the automatic mode.
        level: Share of outcomes inside the range, or None if unknown.
    """

    forecast: pd.DataFrame
    total: pd.DataFrame
    labels: pd.DataFrame | None = None
    history: pd.DataFrame | None = None
    past: pd.DataFrame | None = None
    simple: str = ""
    choices: pd.DataFrame | None = None
    changes: pd.DataFrame | None = None
    checks: pd.DataFrame | None = None
    report: list[str] = dataclasses.field(default_factory=list)
    level: float | None = None

    @property
    def ranged(self) -> bool:
        """Tells whether the forecast has a range."""
        return bool(self.forecast["low"].notna().any())


def _whole(dates: pd.Series) -> bool:
    return pd.api.types.is_integer_dtype(dates)


def _keyed(frame: pd.DataFrame) -> pd.DataFrame:
    """Reads the names of series and their dates."""
    if "ds" not in frame:
        raise ValueError(
            "The table lacks the column ds with the dates. Map your own names "
            'with columns={"date": "ds", "sales": "forecast"}'
        )
    dates = frame["ds"]
    return frame.assign(
        unique_id=_series_ids(frame),
        ds=dates if _whole(dates) else _timestamps(dates),
    )


def _points(source: DataSource, columns=None) -> pd.DataFrame:
    """Reads a table of forecasts under any of the usual names."""
    frame = read_data(source).rename(columns=dict(columns or {}))
    frame = _keyed(frame.rename(columns=_ALIASES).reset_index(drop=True))
    if "forecast" not in frame:
        raise ValueError(
            "The table lacks the column forecast (or prediction). Map your "
            'own name with columns={"sales": "forecast"}'
        )
    if frame.duplicated(_KEYS).any():
        raise ValueError(
            "The table has several forecasts for one series and date. Keep "
            "one model and one forecast date"
        )
    numbers = {
        name: pd.to_numeric(frame[name]) if name in frame else np.nan
        for name in VALUES
    }
    frame = frame.assign(**numbers).astype(dict.fromkeys(VALUES, float))
    if frame["low"].notna().any() != frame["high"].notna().any():
        raise ValueError("Give both low and high, or neither")
    return frame[[*_KEYS, *VALUES]].sort_values(_KEYS, ignore_index=True)


def _rows(
    history, columns=None
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Reads past rows and the repairs that clean_data made to them."""
    if history is None:
        return None, None
    changes = getattr(history, "changes", None)
    frame = getattr(history, "data", history)
    frame = read_data(frame).rename(columns=dict(columns or {}))
    frame = _keyed(frame.reset_index(drop=True))
    if "y" not in frame:
        raise ValueError("The history lacks the column y with past values")
    frame = frame.assign(y=pd.to_numeric(frame["y"])).dropna(subset="y")
    return frame[[*_KEYS, "y"]].sort_values(_KEYS, ignore_index=True), changes


def _sums(points: pd.DataFrame) -> pd.DataFrame:
    """Adds up all series. The sum of the ranges is wider than needed."""
    return points.groupby("ds")[VALUES].sum(min_count=1).reset_index()


def _total(config, fit, points: pd.DataFrame, level: float) -> pd.DataFrame:
    """Measures the range of the total by the errors of past totals.

    An outcome can be missing for some series. Each step then uses the past
    dates that know the most series.
    """
    errors = fit.calibration
    errors = errors[errors["model"] == "ensemble"]
    keys = ["origin", "ds", "horizon"]
    known = errors.groupby(keys)["unique_id"].transform("size")
    most = known.groupby(errors["horizon"]).transform("max")
    errors = errors[known == most]
    source = errors.groupby(keys, as_index=False).agg(
        actual=("actual", "sum"),
        prediction=("prediction", "sum"),
        available_at=("available_at", "max"),
    )
    targets = _step_labels.encoded(config, _sums(points))
    targets = targets.assign(
        origin=fit.first.origin,
        horizon=np.arange(1, len(targets) + 1),
        prediction=targets["forecast"],
    )
    history = _short_series.panel(fit).groupby("ds")["y"].sum().reset_index()
    one = {"unique_id": "total", "model": "ensemble"}
    found = calibration.calibrated_intervals(
        source.assign(**one),
        targets.assign(**one),
        calibration.SCALED,
        level,
        history=history.assign(**one),
    )
    found = found.assign(low=found["lower"], high=found["upper"])
    if (points["low"] >= 0).all():
        found["low"] = found["low"].clip(lower=0)
    return _step_labels.decoded(config, found[["ds", *VALUES]])


def _past(config, fit) -> tuple[pd.DataFrame | None, str]:
    """Returns forecasts of past dates beside the value a season earlier."""
    rows = checks.evidence(fit)
    if rows.empty:
        return None, ""
    season = presets.season(config.freq)
    words = "the last value"
    if season > 1:
        # pylint: disable-next=protected-access
        ago = checks._season_ago(rows, _short_series.panel(fit), season)
        if len(ago):
            rows, words = ago, plain.season_ago(season, config.freq)
    rows = rows.rename(columns={"reference": "simple"})
    names = [*_KEYS, "origin", "actual", "prediction", "simple"]
    return _step_labels.decoded(config, rows[names]), words


def _said(value) -> str:
    """Writes a setting as text."""
    if isinstance(value, abc.Mapping):
        return ", ".join(f"{name}: {_said(v)}" for name, v in value.items())
    if isinstance(value, (list, tuple)):
        value = ", ".join(map(str, value))
    return "none" if value is None or value == "" else str(value)


def _chosen(predictor: Predictor) -> pd.DataFrame:
    """Lists the settings of a predictor and the models that it tested."""
    schema = predictor.input_schema
    horizon = predictor._config.horizon  # pylint: disable=protected-access
    found = [
        ("horizon", str(horizon), "periods to forecast"),
        ("freq", str(schema["freq"]), "calendar of the dates"),
        ("known", _said(schema["known"]), "inputs known ahead"),
        ("past", _said(schema["past"]), "inputs known up to today"),
    ]
    return pd.concat([pd.DataFrame(found, columns=_CHOICE), _models(predictor)])


def _models(predictor: Predictor) -> pd.DataFrame:
    """Lists the tested models with their weight and past error."""
    # pylint: disable-next=protected-access
    metric = predictor._config.objective.column
    board, errors = predictor.leaderboard(), {}
    if not isinstance(metric, str):
        # The default metric mixes several, so show the plain average miss.
        metric = "mae"
    if not board.empty:
        errors = board.set_index("model")[metric].to_dict()
    found = []
    weights = predictor.weights
    for name, share in sorted(weights.items(), key=lambda pair: -pair[1]):
        reason = "in the mix" if share else "did not improve the mix"
        if name in errors:
            reason += f", {metric} of {plain.number(errors[name])} in tests"
        found.append((f"model {name}", f"{share:.0%}", reason))
    return pd.DataFrame(found, columns=_CHOICE)


def _from_predictor(
    predictor: Predictor, points: pd.DataFrame, level: float
) -> Contents:
    """Adds what a fitted predictor knows to its forecast."""
    # pylint: disable-next=protected-access
    config, fit = predictor._config, predictor._state
    ranged = fit.calibration is not None
    history = _short_series.panel(fit)
    if _short_gaps.FILLED in history:
        history = history[~history[_short_gaps.FILLED].astype(bool)]
    history = _step_labels.decoded(config, history[[*_KEYS, "y"]])
    past, words = _past(config, fit)
    return Contents(
        points,
        _total(config, fit, points, level) if ranged else _sums(points),
        history=history.reset_index(drop=True),
        past=past,
        simple=words,
        choices=_chosen(predictor),
        level=level if ranged else None,
    )


def _labels(table: pd.DataFrame, names: list[str]) -> pd.Series:
    """Joins the columns that name a series like the automatic mode does."""
    if not names:
        return pd.Series("series", table.index)
    parts = [_messy_text.written(table[name]).str.strip() for name in names]
    return parts[0].str.cat(parts[1:], sep=_JOIN) if parts[1:] else parts[0]


def _told(result) -> list[str]:
    """Returns the report of a result, without its advice on Python code."""
    text, _, last = str(result).rpartition("\n\n")
    return (text if last.startswith("Next:") else str(result)).splitlines()


def _from_result(result) -> Contents:
    """Reads the result of the automatic mode."""
    settings, table = result.settings, result.forecast
    date = settings.date if isinstance(settings.date, str) else "date"
    names = [name for name in table if name not in (date, *VALUES)]
    keys = _labels(table, names)
    points = table[[date, *VALUES]].rename(columns={date: "ds"})
    base = _from_predictor(
        result.predictor, _points(points.assign(unique_id=keys)), settings.level
    )
    history, changes = _rows(result.clean)
    labels = table[names].set_axis(keys.to_numpy())
    models = base.choices[base.choices["setting"].str.startswith("model ")]
    choices = result.choices.assign(value=result.choices["value"].map(_said))
    return dataclasses.replace(
        base,
        labels=labels[~labels.index.duplicated()],
        history=history,
        changes=changes,
        checks=None if result.trust is None else result.trust.table,
        choices=pd.concat([choices, models]),
        report=_told(result),
    )


def collect(forecast, history, future, level, columns) -> Contents:
    """Reads a predictor, an automatic result or a table of forecasts."""
    if hasattr(forecast, "predictor") and hasattr(forecast, "choices"):
        contents = _from_result(forecast)
    elif isinstance(forecast, Predictor):
        # pylint: disable-next=protected-access
        ranged = forecast._state.calibration is not None
        rows = (
            forecast.predict_intervals(future, level=level)
            if ranged
            else forecast.predict(future)
        )
        contents = _from_predictor(forecast, _points(rows), level)
    else:
        points = _points(forecast, columns)
        contents = Contents(points, _sums(points))
    rows, changes = _rows(history, columns)
    if rows is not None:
        contents = dataclasses.replace(contents, history=rows)
    if changes is not None:
        contents = dataclasses.replace(contents, changes=changes)
    if contents.labels is None:
        names = contents.forecast["unique_id"].unique()
        labels = pd.DataFrame({"series": names}, index=names)
        contents = dataclasses.replace(contents, labels=labels)
    return contents
