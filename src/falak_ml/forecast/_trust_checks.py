# SPDX-License-Identifier: SUL-1.0
"""Check a fitted predictor for leaks, luck, bad ranges and instability."""

import dataclasses
import math

import numpy as np
import pandas as pd
from scipy import stats
from sklearn import base

from falak_ml.forecast import _input_leaks
from falak_ml.forecast import _leak_formulas
from falak_ml.forecast import _plain_words as plain
from falak_ml.forecast import _predictor_calibration as calibration
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _predictor_panel
from falak_ml.forecast import _predictor_presets as presets
from falak_ml.forecast import _predictor_stages as layers
from falak_ml.forecast import _progress
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import _short_series
from falak_ml.forecast import no_change
from falak_ml.forecast import trial_log
from falak_ml.forecast.neural import _Neural
from falak_ml.forecast.regression import _Regression

PASS, FAIL, UNKNOWN = "pass", "fail", "not checked"
_WINDOWS = 3
_SEEDS = (101, 102, 103)
# The most forecast dates on which a full report trains the models again.
RETRAINED = _WINDOWS + len(_SEEDS)
_LEVEL = 0.8
_FEWEST_RANGES = 5
# Shares of the usual error that count as a real gain or a real wobble.
_GAIN = 0.05
_WOBBLE = 0.5


@dataclasses.dataclass(frozen=True)
class Line:
    """One check, what it found and what to do next."""

    check: str
    status: str
    finding: str
    next_step: str = ""


def evidence(fit: fitting.Fit) -> pd.DataFrame:
    """Returns past forecasts of the deployed blend with their outcomes."""
    frames = [
        frame[frame["model"] == "ensemble"]
        for frame in (fit.validation, fit.calibration)
        if frame is not None and not frame.empty
    ]
    if not frames:
        return pd.DataFrame(columns=["origin"])
    return pd.concat(frames, ignore_index=True)


def inputs(config, fit: fitting.Fit) -> Line:
    """Looks for inputs that hold answers from the future."""
    check = "Inputs were known in time"
    functions = _input_leaks.date_functions(fit.recipes)
    count = len(config.known) + len(config.past) + len(functions)
    if not count:
        return Line(check, PASS, "The model uses no inputs besides the target.")
    history = fit.history
    if fit.ended is not None:
        history = _short_series.join(history, fit.ended)
    found = _input_leaks.scan(config, history, fit.recipes, untested=True)
    short = found["match"] == _leak_formulas.UNTESTED
    if not short.all():
        names = ", ".join(map(repr, found.loc[~short, "input"]))
        return Line(
            check,
            FAIL,
            f"{names} can be used to work out answers from the future.",
            "Remove or lag these columns, or correct known_at, then fit again.",
        )
    text = f"None of the {count} inputs gives answers away."
    if len(found):
        names = ", ".join(map(repr, found["input"]))
        text = (
            "No input repeats later targets. Too few rows to tell whether "
            f"{names} averages them."
        )
    return Line(check, PASS, text)


def _replay(config, history, recipes, counts, windows) -> pd.DataFrame:
    """Backtests the voted recipes without counting them as new trials."""
    with trial_log.paused(), _progress.shown(False):
        rows = fitting._backtests(  # pylint: disable=protected-access
            config, history, windows, None, recipes
        )
    return fitting.combine(layers.frames(rows), counts)


def _shuffle(history: pd.DataFrame) -> pd.DataFrame:
    """Puts the targets of each series in a random order."""
    rows = np.arange(len(history))
    if _short_gaps.FILLED in history:
        rows = rows[~history[_short_gaps.FILLED].to_numpy()]
    noise = np.random.default_rng(0).random(len(rows))
    code = pd.factorize(history["unique_id"])[0][rows]
    values = history["y"].to_numpy(copy=True)
    values[rows] = values[rows[np.lexsort((noise, code))]]
    return history.assign(y=values)


def _gains(rows: pd.DataFrame, history: pd.DataFrame) -> tuple:
    """Compares forecasts with the median of earlier targets.

    Returns:
        The share of the median's error removed in each series and window.
    """
    gains = []
    targets = dict(list(history.groupby("unique_id", sort=False)))
    for (name, _), group in rows.groupby(["unique_id", "origin"]):
        series = targets[name]
        past = series.loc[series["ds"] <= group["train_end"].iat[0], "y"]
        actual = group["actual"].to_numpy()
        usual = np.abs(actual - past.median()).mean()
        error = np.abs(actual - group["prediction"].to_numpy()).mean()
        if usual > 0:
            gains.append(1 - error / usual)
    return np.array(gains)


def shuffled(config, fit: fitting.Fit, rows: pd.DataFrame) -> Line:
    """Retrains on answers in random order, which nobody can predict."""
    check = "Can't predict shuffled answers"
    history = _shuffle(fit.history)
    windows = min(max(rows["origin"].nunique(), 1), _WINDOWS)
    recipes = {name: fit.recipes[name] for name in fit.counts}
    _progress.say("Training again on answers in random order")
    gains = _gains(
        _replay(config, history, recipes, fit.counts, windows), history
    )
    if len(gains) < 2:
        return Line(check, UNKNOWN, "Too few past windows to retrain on.")
    gain = float(np.median(gains))
    margin = stats.t.ppf(0.99, len(gains) - 1) * stats.sem(gains)
    if gain > _GAIN and gains.mean() > margin:
        return Line(
            check,
            FAIL,
            f"Its error is {gain:.0%} below a constant guess when the answers "
            "are in random order, so it can see them.",
            "Look for a model that reads data after the forecast date.",
        )
    return Line(
        check, PASS, "Retrained on random answers, it does no better than luck."
    )


def _season_ago(rows, history, season) -> pd.DataFrame:
    """Replaces the last value by the one from the same time last season."""
    order = history.groupby("unique_id").cumcount().to_numpy()
    index = pd.MultiIndex.from_arrays([history["unique_id"], history["ds"]])
    first = np.arange(len(history)) - order
    place = index.get_indexer(
        pd.MultiIndex.from_arrays([rows["unique_id"], rows["ds"]])
    )
    ahead = (rows["horizon"] + rows["bridge"]).to_numpy()
    source = place - season * np.ceil(ahead / season).astype(int)
    kept = (place >= 0) & (source >= first[place])
    values = history["y"].to_numpy()[source[kept]]
    return rows[kept].assign(reference=values)


def _beats(rows: pd.DataFrame, check: str, metric: str) -> Line:
    """Tests past forecasts against the value in their reference column."""
    if rows.empty:
        return Line(
            check,
            UNKNOWN,
            "There are no past forecasts to compare.",
            "Call fit with windows=8 or more.",
        )
    result = no_change.compare_no_change(rows, metric=metric).table.iloc[0]
    count = result.origins
    dates = f"over {count} forecast date" + ("" if count == 1 else "s")
    if result.status == "identical":
        return Line(check, FAIL, f"It makes the same forecast {dates}.")
    side = "lower" if result.skill > 0 else "higher"
    finding = f"Its {metric} is {abs(result.skill):.0%} {side} {dates}"
    if result.status == "better":
        return Line(check, PASS, f"{finding}.")
    unclear = result.status == "unclear"
    if result.status == "too_few" or (unclear and result.skill > _GAIN):
        return Line(
            check,
            UNKNOWN,
            f"{finding}, too few to rule out luck.",
            f"Call fit with windows={max(8, 2 * result.origins)} or more.",
        )
    if unclear:
        finding += ", which could be luck"
    return Line(
        check,
        FAIL,
        f"{finding}.",
        "Use the simple guess, or add inputs that help and more history.",
    )


def simple(config, fit: fitting.Fit, rows: pd.DataFrame) -> list[Line]:
    """Compares the blend with the last value and one from a season ago."""
    metric = no_change.closest(config.objective.metric)
    lines = [_beats(rows, "Beats repeating the last value", metric)]
    season = presets.season(config.freq)
    if season > 1 and not rows.empty:
        history = fit.history
        if fit.ended is not None:
            history = _short_series.join(history, fit.ended)
        rows = _season_ago(rows, history.reset_index(drop=True), season)
        words = plain.season_ago(season, config.freq)
        lines.append(_beats(rows, f"Beats repeating {words}", metric))
    return lines


def _coverage(
    rows: pd.DataFrame, history: pd.DataFrame, first: int
) -> np.ndarray:
    """Replays ranges, each from the errors of earlier dates only."""
    origins, held = np.sort(rows["origin"].unique()), []
    for origin in origins[first:]:
        targets = rows[rows["origin"] == origin].reset_index(drop=True)
        past = rows[rows["available_at"] < origin].reset_index(drop=True)
        found = calibration.calibrated_intervals(
            past,
            targets,
            calibration.SCALED,
            _LEVEL,
            history=history[history["ds"] < origin],
        )
        held.append(
            found["actual"].between(found["lower"], found["upper"]).mean()
        )
    return np.array(held)


def ranges(fit: fitting.Fit) -> Line:
    """Counts how often past ranges held the outcome."""
    check = f"{_LEVEL:.0%} ranges hold"
    rows = evidence(dataclasses.replace(fit, validation=pd.DataFrame()))
    # An 80% range needs nine errors, and a window counts as three at most.
    pooled = max(1, fit.history["unique_id"].nunique())
    pooled *= min(3, int(rows["horizon"].max())) if len(rows) else 1
    first = math.ceil(9 / pooled) + int(
        rows.get("bridge", pd.Series([0])).any()
    )
    dates = rows["origin"].nunique()
    if dates < first + _FEWEST_RANGES:
        return Line(
            check,
            UNKNOWN,
            f"{dates} calibration dates are too few to count misses.",
            f"Call fit with calibration_windows={first + _FEWEST_RANGES} "
            "or more.",
        )
    held = _coverage(rows, fit.history, first)
    finding = f"They held {held.mean():.0%} of outcomes on {len(held)} dates."
    missing = _LEVEL - held.mean()
    if missing < _GAIN:
        return Line(check, PASS, finding)
    clear = missing > stats.t.ppf(0.95, len(held) - 1) * stats.sem(held)
    return Line(
        check,
        FAIL if clear else UNKNOWN,
        finding if clear else f"{finding} That could still be bad luck.",
        f"Call fit with calibration_windows={2 * dates} or more.",
    )


def _reseeded(recipe, seed: int):
    """Changes every random seed of a recipe, or returns None without one."""
    if isinstance(recipe, _Neural):
        return dataclasses.replace(recipe, seed=seed)
    inner = getattr(recipe, "model", None)
    if inner is not None and dataclasses.is_dataclass(recipe):
        inner = _reseeded(inner, seed)
        return inner and dataclasses.replace(recipe, model=inner)
    if not isinstance(recipe, _Regression):
        return None
    names = [
        name
        for name, value in recipe.estimator.get_params().items()
        if name.split("__")[-1] in ("random_state", "random_seed", "seed")
        and value is not None
    ]
    if not names:
        return None
    estimator = base.clone(recipe.estimator).set_params(
        **dict.fromkeys(names, seed)
    )
    return dataclasses.replace(recipe, estimator=estimator)


def _origins(rows: pd.DataFrame) -> pd.DataFrame:
    """Averages the absolute errors of each forecast date."""
    gaps = (rows["prediction"] - rows["actual"]).abs()
    return gaps.groupby(rows["origin"]).mean()


def stable(config, fit: fitting.Fit, rows: pd.DataFrame) -> Line:
    """Retrains with other random seeds and compares the forecasts."""
    check = "Same answer with another random seed"
    recipes = {name: fit.recipes[name] for name in fit.counts}
    if all(_reseeded(recipe, 0) is None for recipe in recipes.values()):
        return Line(check, PASS, "No model in use draws random numbers.")
    _progress.say(f"Training again with {len(_SEEDS)} other random seeds")
    forecasts = [
        _replay(
            config,
            fit.history,
            {
                name: _reseeded(recipe, seed) or recipe
                for name, recipe in recipes.items()
            },
            fit.counts,
            1,
        )
        for seed in _SEEDS
    ]
    if rows.empty:
        rows = forecasts[0]
    spread = np.std([item["prediction"] for item in forecasts], axis=0, ddof=1)
    error = _origins(rows).mean()
    if not error > 0:
        return Line(check, UNKNOWN, "Past forecasts had no errors to compare.")
    share = spread.mean() / error
    finding = f"New seeds move forecasts by {share:.0%} of the usual error."
    if share > _WOBBLE:
        return Line(
            check,
            FAIL,
            finding,
            "Average several seeds, use a larger ensemble or a simpler model.",
        )
    return Line(check, PASS, finding)


def final_look(config, fit: fitting.Fit, rows: pd.DataFrame, test) -> Line:
    """Scores data that no earlier step has seen, once."""
    check = "Holds up on untouched data"
    if test is None:
        return Line(
            check,
            UNKNOWN,
            "No untouched data was given.",
            "Pass the rows after training as test, once, at the very end.",
        )
    new = _predictor_panel.observed(config, fit, test, models="ensemble")
    error = (new["prediction"] - new["actual"]).abs().mean()
    past = _origins(rows)
    past = np.log(past[past > 0].to_numpy(dtype=float))
    if len(past) < _WINDOWS:
        return Line(
            check,
            UNKNOWN,
            f"Its mean error is {error:.4g}, with too few past dates to "
            "say what is usual.",
            f"Call fit with windows={_WINDOWS} or more.",
        )
    # One new date varies by itself and around an average that isn't exact.
    margin = stats.t.ppf(0.975, len(past) - 1) * past.std(ddof=1)
    limit = np.exp(past.mean() + margin * math.sqrt(1 + 1 / len(past)))
    finding = (
        f"Its mean error is {error:.4g}, against {np.exp(past.mean()):.4g} "
        "in a typical past window"
    )
    if error > limit:
        return Line(
            check,
            FAIL,
            f"{finding} and at most {limit:.4g} by chance.",
            "Check what changed in the data before using the forecast.",
        )
    return Line(check, PASS, f"{finding}.")
