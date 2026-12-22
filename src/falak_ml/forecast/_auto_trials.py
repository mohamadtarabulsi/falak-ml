# SPDX-License-Identifier: SUL-1.0
"""Keep an input only if it is honest and helps on past dates."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _auto_engine as engine
from falak_ml.forecast import _calendar_guess as calendar
from falak_ml.forecast import _leak_formulas
from falak_ml.forecast.settings import Settings

_WINDOWS = 3
_SMALLEST = 0.001
_SERIES = 100
# Models fitted to each series alone ignore most inputs.
_POOLED = ("ridge", "hist_boosting", "direct_ridge")


def _early(
    prepared: engine.Prepared, freq: str | int, held: int
) -> pd.DataFrame:
    """Leaves out the held periods, which later measure the final error.

    Series spread over the table stand in for all of a very large one.
    """
    history = prepared.history
    keys = history["unique_id"].unique()
    some = np.linspace(0, len(keys) - 1, min(len(keys), _SERIES)).astype(int)
    history = history[history["unique_id"].isin(keys[some])]
    # Periods without any row count too, as when a shop is closed.
    place = calendar.places(history["ds"], freq)
    return history[place <= place.max() - held]


def _tests(settings: Settings) -> dict[str, int]:
    """Divides one or two long tests into three short ones.

    One long test starts early, when a short history has shown little of what
    an input does. An input that is known ahead helps short and long forecasts
    alike. One that ends with the target helps short ones more, so it keeps
    the full horizon.
    """
    windows, horizon = settings.windows, settings.horizon
    if not settings.past and windows < _WINDOWS <= windows * horizon:
        windows, horizon = _WINDOWS, windows * horizon // _WINDOWS
    return {"windows": windows, "horizon": horizon}


def _loss(history: pd.DataFrame, settings: Settings) -> tuple[float, float]:
    """Returns the lowest and the mean past error of models with inputs.

    Trees need about 20 rows with a promotion to notice it, and linear models
    a few. So the mean decides if the best model saw no difference.
    """
    predictor = engine.declare(settings)
    windows = min(settings.windows, _WINDOWS)
    choices = predictor.candidates(
        history, preset="medium_quality", windows=windows
    )
    choices = {name: choices[name] for name in _POOLED if name in choices}
    predictor.fit(
        history, choices, ensemble_size=1, on_error="skip", windows=windows
    )
    board = predictor.leaderboard().set_index("model")[settings.metric]
    return float(board.min()), float(board[board.index.isin(choices)].mean())


def leaks(prepared: engine.Prepared, settings: Settings) -> dict[str, str]:
    """Names the inputs that hold answers from the future."""
    if not settings.known and not settings.past:
        return {}
    found = engine.declare(settings).check_inputs(prepared.history)
    return {
        row.input: "not used, as it gives the answer away"
        for row in found.itertuples()
        if row.match != _leak_formulas.UNTESTED
    }


def without(settings: Settings, names) -> Settings:
    """Removes inputs from the settings."""
    known = [name for name in settings.known if name not in names]
    past = [name for name in settings.past if name not in names]
    used = {*known, *past}
    flags = {
        name: words
        for name, words in settings.flags.items()
        if any(f"{name}={word}" in used for word in words)
    }
    return dataclasses.replace(settings, known=known, past=past, flags=flags)


def _choices(settings: Settings) -> list[Settings]:
    """Lists the settings without inputs, with one kind and with all."""
    known, past = settings.known, settings.past
    options = [without(settings, (*known, *past))]
    if known and past:
        options += [without(settings, past), without(settings, known)]
    return options + [settings] * bool(known or past)


def _why(best: float, everything: float) -> str:
    """Explains why inputs were dropped, given both errors."""
    better = 1 - best / everything if everything else 0.0
    if better < _SMALLEST:
        return "not used, as it did not lower the error on past dates"
    return f"not used, as past dates have {better:.1%} less error without"


def helpful(
    prepared: engine.Prepared, settings: Settings
) -> tuple[Settings, dict[str, str]]:
    """Compares the models with all inputs, with fewer and with none.

    Fewer inputs win a tie.

    Returns:
        The settings with the lowest past error, and why inputs were dropped.
    """
    options = _choices(settings)
    if len(options) == 1:
        return settings, {}
    held = settings.calibration_windows * settings.horizon
    history = _early(prepared, settings.freq, held)
    # A series needs that much less for the tests that are left.
    least = max(0, settings.min_history - held)
    change = {"min_history": least, **_tests(settings)}
    losses = [
        _loss(history, dataclasses.replace(option, **change))
        for option in options
    ]
    best = losses.index(min(losses))
    kept = {*options[best].known, *options[best].past}
    why = _why(losses[best][0], losses[-1][0])
    dropped = {*settings.known, *settings.past} - kept
    return options[best], dict.fromkeys(sorted(dropped), why)
