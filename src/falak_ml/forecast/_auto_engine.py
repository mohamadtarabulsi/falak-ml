# SPDX-License-Identifier: SUL-1.0
"""Turn a table and a complete set of settings into a tested forecast."""

import copy
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _auto_dates
from falak_ml.forecast import _auto_history
from falak_ml.forecast import _auto_horizon
from falak_ml.forecast import _auto_inputs
from falak_ml.forecast import _auto_network
from falak_ml.forecast import _auto_openings
from falak_ml.forecast import _auto_table
from falak_ml.forecast import _column_roles as roles
from falak_ml.forecast import _input_words
from falak_ml.forecast import _predictor_calibration as calibration
from falak_ml.forecast import _predictor_presets as presets
from falak_ml.forecast import _pretrained_presets as pretrained
from falak_ml.forecast import cleaning
from falak_ml.forecast import predictor as predictors
from falak_ml.forecast import trust
from falak_ml.forecast.catalog import model
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.settings import Settings

# Settings that name columns.
_USES = (
    "date",
    "target",
    "series",
    "stock",
    "flags",
    "known",
    "past",
    "static",
    "categorical",
)

# Ranges from the errors that also chose the models. Choosing makes errors look
# small, so ranges are a little wider than those errors say. On 94 short tables
# with 50 series or more, from sales, flights, homes, jobs, states, countries
# and M4, 80% ranges held 82% of the later values on average. In 76% of the
# tables it was 75% to 90%, and 48% in the worst, when a crisis hit all series.
# With 10 to 20 series only 28% of 29 tables were in that band.
_ENOUGH = 50
_WIDER = 1.2


@dataclasses.dataclass(frozen=True)
class Prepared:
    """A table that is ready for training.

    Attributes:
        history: Rows with a target.
        future: Known inputs of the dates ahead, if there are any.
        ahead: Series and dates to forecast.
        clean: Record of the repairs.
        names: Column names of the source.
        notes: Rows and dates that were set aside.
        doubts: One sentence per group of series with a rough forecast, and
            per input with words that the models do not know.
    """

    history: pd.DataFrame
    future: pd.DataFrame | None
    ahead: _auto_dates.Ahead
    clean: cleaning.CleanData
    names: _auto_table.Names
    notes: list[str]
    doubts: list[str]


def clean(
    frame: pd.DataFrame, *, date, target, series, **options
) -> tuple[cleaning.CleanData, _auto_table.Names]:
    """Renames the columns and repairs the rows with clean_data's options."""
    table, names = _auto_table.shape(frame, date, target, series)
    result = cleaning.clean_data(table, **options)
    notes = (*names.notes, *result.notes)
    return dataclasses.replace(result, notes=notes), names


def missing(frame: pd.DataFrame, settings: Settings) -> str:
    """Names the columns that the settings need and a table lacks."""
    ready = {*frame, roles.COUNT}
    # A column with the name of a field gets another one on the way.
    ready |= {f"{name}_" for name in ("unique_id", "ds", "y") if name in frame}
    # A text column has one input per word, such as color=red.
    ready |= {
        f"{k}={word}" for k, words in settings.flags.items() for word in words
    }
    lost = {}
    for use in _USES:
        for name in roles.many(getattr(settings, use)):
            if name not in ready:
                lost.setdefault(name, use)
    if not lost:
        return ""
    names = ", ".join(f"{name!r} ({use})" for name, use in lost.items())
    return (
        f"The table has no column {names}. Its columns are {list(frame)}. "
        "If a column has a new name, put that into the setting in brackets"
    )


def _check_length(
    table: pd.DataFrame, going: pd.Index, settings: Settings
) -> None:
    """Explains tests that need more history than any series has."""
    spans = _auto_history.measure(table, settings.freq).table.loc[going]
    longest = spans["end"].max() - spans["start"].min() + 1
    if longest < settings.min_history:
        raise ValueError(
            f"These settings need {settings.min_history} periods without a "
            f"long pause, and the longest series has {longest}. Use auto to "
            "choose again, or lower windows, calibration_windows and "
            "min_history"
        )


def _needed(settings: Settings) -> int:
    """Returns the periods that the tests need, with something to learn from."""
    tests = settings.windows + settings.calibration_windows + 1
    horizon = _auto_horizon.count(settings.horizon, settings.freq)
    return max(settings.min_history, tests * horizon)


def prepare(data: DataSource, settings: Settings) -> Prepared:
    """Applies every setting that comes before training.

    Raises:
        ValueError: If a column is missing, no date or too little history is
            left, or a known input ends too early.
    """
    frame = _auto_table.load(data)
    if lost := missing(frame, settings):
        raise ValueError(lost)
    result, names = clean(
        frame,
        date=settings.date,
        target=settings.target,
        series=settings.series,
        freq=settings.freq,
        combine=settings.combine,
        empty=settings.empty,
        stock=settings.stock,
        fix=settings.fix,
    )
    table, notes, doubts = result.data, [], []
    if settings.cut_gaps:
        table, notes = _auto_history.cut(table, settings.freq, settings.max_gap)
        table, opened, doubts = _auto_openings.cut(
            table, settings.freq, settings.horizon, _needed(settings)
        )
        notes = [*opened, *notes]
    table, ended = _auto_history.stopped(
        table, settings.freq, settings.max_gap, settings.keep_ended
    )
    last = table.loc[table["y"].notna(), "ds"].max()
    periods = _auto_horizon.count(settings.horizon, settings.freq, last)
    settings = dataclasses.replace(settings, horizon=periods)
    ahead = _auto_dates.ahead(
        result.data,
        table,
        freq=settings.freq,
        horizon=settings.horizon,
        max_gap=settings.max_gap,
        skip_closed=settings.skip_closed,
    )
    _check_length(table, ahead.going, settings)
    doubts += _input_words.strange(table, settings, last, ahead.wanted)
    same = _input_words.merged(table, settings)
    result = dataclasses.replace(result, notes=(*result.notes, *same))
    # Notes on single series can be many, so they come last.
    notes = [*ahead.notes, *notes, *ended]
    history, future = _auto_inputs.prepare(table, settings, last, ahead)
    return Prepared(history, future, ahead, result, names, notes, doubts)


def counted(settings: Settings, prepared: Prepared) -> Settings:
    """Writes a horizon such as 1 month as the number of periods ahead."""
    return dataclasses.replace(settings, horizon=len(prepared.ahead.dates))


def declare(settings: Settings) -> predictors.Predictor:
    """Builds the untrained predictor that the settings describe."""
    return predictors.Predictor(
        settings.horizon,
        freq=settings.freq,
        known=settings.known,
        past=settings.past,
        static=settings.static,
        categorical=settings.categorical,
        metric=settings.metric,
        metric_period=(
            settings.season if settings.metric in ("mase", "rmsse") else None
        ),
        max_gap=settings.max_gap,
        min_history=settings.min_history,
        keep_ended=settings.keep_ended,
    )


def _named(name: str, history: pd.DataFrame, settings: Settings):
    """Builds a model by name. The network gets a size that fits the table."""
    if name != _auto_network.NAME:
        return model(name)
    tests = settings.windows + settings.calibration_windows
    return model(
        name,
        **_auto_network.options(
            history, settings.horizon, settings.freq, tests
        ),
    )


def _lineup(predictor, history, settings: Settings, schedule: dict) -> dict:
    """Adds the models named by the user to those of the preset."""
    named, preset = settings.models, settings.preset
    ready = predictor.candidates(
        history, preset=preset or "high_quality", **schedule
    )
    models = dict(ready) if preset else {}
    for name in named:
        models[name] = ready.get(name) or _named(name, history, settings)
    led = pretrained.leads(preset) and pretrained.NAME in models
    return {
        "models": models,
        "prefer": pretrained.NAME if led and not settings.weights else None,
        "validation_refit": presets.cadence(
            "preset", preset, settings.windows, None
        ),
    }


def train(prepared: Prepared, settings: Settings) -> predictors.Predictor:
    """Compares the models on past dates and trains the winner on all rows."""
    schedule = dict(
        windows=settings.windows,
        calibration_windows=settings.calibration_windows,
    )
    predictor = declare(settings)
    options = {"preset": settings.preset}
    if settings.models:
        options = _lineup(predictor, prepared.history, settings, schedule)
    return predictor.fit(
        prepared.history,
        **options,
        weights=settings.weights or None,
        on_error="skip",
        keep="blend",
        time_limit=settings.time_limit,
        **schedule,
    )


def _ranged(
    fitted: predictors.Predictor, prepared: Prepared, settings: Settings
) -> pd.DataFrame:
    """Forecasts with a range.

    A short history has no room for dates that only measure the range. With
    enough series, their errors on the dates that chose the models do.
    """
    if settings.calibration_windows:
        return fitted.predict_intervals(prepared.future, level=settings.level)
    # pylint: disable=protected-access
    errors = calibration.basis(fitted._state)
    if errors["unique_id"].nunique() < _ENOUGH:
        rows = fitted.predict(prepared.future)
        return rows.assign(lower=np.nan, upper=np.nan)
    twin = copy.copy(fitted)
    twin._fit = dataclasses.replace(fitted._state, calibration=errors)
    rows = twin.predict_intervals(prepared.future, level=settings.level)
    point = rows["prediction"]
    return rows.assign(
        lower=point + _WIDER * (rows["lower"] - point),
        upper=point + _WIDER * (rows["upper"] - point),
    )


def forecast(
    fitted: predictors.Predictor, prepared: Prepared, settings: Settings
) -> pd.DataFrame:
    """Writes the forecast with its range under the names of the source.

    If past forecasts were nearly always too low, the range lies above the
    forecast. It then starts at the forecast, so that no number contradicts
    another.
    """
    rows = _ranged(fitted, prepared, settings)
    rows = rows.merge(prepared.ahead.wanted, on=["unique_id", "ds"])
    rows = rows[["unique_id", "ds", "prediction", "lower", "upper"]]
    rows = rows.rename(
        columns={"prediction": "forecast", "lower": "low", "upper": "high"}
    )
    values = ["forecast", "low", "high"]
    rows["low"] = rows["low"].clip(upper=rows["forecast"])
    rows["high"] = rows["high"].clip(lower=rows["forecast"])
    rows[values] = rows[values].clip(lower=settings.lowest)
    return prepared.names.restore(rows)


def check(
    fitted: predictors.Predictor, settings: Settings
) -> trust.TrustReport | None:
    """Runs the trust report that was asked for."""
    if settings.trust == "none":
        return None
    return fitted.trust_report(retrain=settings.trust == "full")
