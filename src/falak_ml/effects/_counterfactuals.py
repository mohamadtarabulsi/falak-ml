# SPDX-License-Identifier: SUL-1.0
"""Draws the line that a series would have followed without the event."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml import forecast
from falak_ml.effects import _panels
from falak_ml.effects import _simplex
from falak_ml.forecast import _output


@dataclasses.dataclass(frozen=True, eq=False)
class Case:
    """One series with an event and the series it is compared with.

    Attributes:
        target: Values up to the end of the comparison.
        others: One column per series without the event.
        start: Position of the first value after the event.
        count: Number of places averaged in the target.
        dates: Dates of the values.
        season: Length of the cycle in periods.
    """

    target: np.ndarray
    others: np.ndarray
    start: int
    count: int
    dates: pd.Index
    season: int

    @property
    def before(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns both sides before the event."""
        return self.target[: self.start], self.others[: self.start]


@dataclasses.dataclass(frozen=True, eq=False)
class Line:
    """The expected path and how much each comparison series counts."""

    expected: np.ndarray
    weights: np.ndarray | None = None


def before_after(case: Case) -> Line:
    """Expects the average of the same number of periods before the event."""
    length = len(case.target) - case.start
    level = case.target[max(0, case.start - length) : case.start].mean()
    return Line(np.full(len(case.target), level))


def _shifted(case: Case, weights: np.ndarray, when=None) -> Line:
    """Moves the mix of other series to the level of the target."""
    mix = case.others @ weights
    gap = (case.target - mix)[: case.start]
    level = gap.mean() if when is None else gap @ when
    return Line(mix + level, weights)


def same_change(case: Case) -> Line:
    """Expects the average change of the other series."""
    count = case.others.shape[1]
    return _shifted(case, np.full(count, 1 / count))


def synthetic_control(case: Case) -> Line:
    """Mixes other series so that they match the target before the event."""
    weights = _simplex.weights(case.before[1], case.before[0])
    return Line(case.others @ weights, weights)


def _centered(values: np.ndarray) -> np.ndarray:
    return values - values.mean(axis=0)


def synthetic_did(case: Case) -> Line:
    """Mixes other series by shape and weighs the dates before the event.

    Follows Arkhangelsky and others (2021), "Synthetic
    Difference-in-Differences". The penalty spreads the weight over more
    series, and the dates count more if they predict the time after.
    """
    target, others = case.before
    steps = np.diff(others, axis=0)
    noise = float(steps.std(ddof=1)) if steps.size > 1 else 0.0
    length = len(case.target) - case.start
    penalty = noise**2 * np.sqrt(case.count * length) * case.start
    weights = _simplex.weights(_centered(others), _centered(target), penalty)
    later = case.others[case.start :].mean(axis=0)
    when = _simplex.weights(
        _centered(others.T),
        _centered(later),
        (1e-6 * noise) ** 2 * others.shape[1],
    )
    return _shifted(case, weights, when)


def _corrections(others, left, strengths) -> list[np.ndarray]:
    """Returns ridge weights that explain what a mix leaves over."""
    spread = others - others.mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh(spread.T @ spread)
    pulled = vectors.T @ spread.T @ left
    values = np.maximum(values, 0)
    top = values.max() or 1.0
    return [vectors @ (pulled / (values + rate * top)) for rate in strengths]


def augmented(case: Case) -> Line:
    """Corrects a synthetic control by ridge regression.

    Follows Ben-Michael, Feller and Rothstein (2021), "The Augmented
    Synthetic Control Method", with levels removed. The strength of the
    correction is the one that predicts the last third before the event best.
    """
    target, others = case.before
    strengths = np.logspace(-4, 2, 13)
    cut = max(2, len(target) * 2 // 3)
    levels = target[:cut].mean(), others[:cut].mean(axis=0)
    first, rest = target - levels[0], others - levels[1]
    weights = _simplex.weights(rest[:cut], first[:cut])
    left = first - rest @ weights
    tried = _corrections(rest[:cut], left[:cut], strengths)
    errors = [np.sum((left - rest @ change)[cut:] ** 2) for change in tried]
    best = strengths[int(np.argmin(errors))]
    first, rest = _centered(target), _centered(others)
    weights = _simplex.weights(rest, first)
    change = _corrections(rest, first - rest @ weights, [best])[0]
    return _shifted(case, weights + change)


def _forecast(case: Case, recipe: abc.Callable) -> Line:
    """Continues the target from its own past."""
    dates, step = case.dates, _panels.frequency(case.dates)
    if not isinstance(step, str):  # Models need dates, and only order matters.
        dates, step = pd.date_range("2001-01-01", periods=len(dates)), "D"
        dates = dates.as_unit("ns")
    frame = pd.DataFrame({"unique_id": "series", "ds": dates})
    past = frame[: case.start].assign(y=case.target[: case.start])
    future = frame[case.start :].reset_index(drop=True)
    found = _output.aligned(future, recipe(past, future, freq=step))
    return Line(np.concatenate([past["y"], found]))


def own_past(case: Case) -> Line:
    """Continues the series with the Theta method."""
    return _forecast(case, forecast.auto_theta(period=case.season))


def own_years(case: Case) -> Line:
    """Continues trend, weekly and yearly cycles of the series."""
    step = _panels.frequency(case.dates)
    year = round(pd.Timedelta(365.25, "D") / _length(step))
    if case.start < 2 * year:
        raise ValueError("needs two years of history")
    cycles = sorted({case.season, year} - {1})
    return _forecast(case, forecast.mfles(tuple(cycles)))


def _length(step) -> pd.Timedelta:
    """Returns the time between two dates."""
    if not isinstance(step, str):
        raise ValueError("needs dates instead of numbers")
    dates = pd.date_range("2001-01-01", periods=13, freq=step)
    return (dates[-1] - dates[0]) / 12


def season(dates: pd.Index) -> int:
    """Suggests a weekly cycle for days, a yearly one for months and so on."""
    try:
        return forecast.seasonal_period(_panels.frequency(dates))
    except (ValueError, KeyError, TypeError):
        return 1


ALONE: dict[str, abc.Callable] = {
    "before_after": before_after,
    "forecast": own_past,
    "forecast_yearly": own_years,
}
COMPARED: dict[str, abc.Callable] = {
    "same_change": same_change,
    "synthetic_control": synthetic_control,
    "synthetic_did": synthetic_did,
    "augmented": augmented,
}


def _picked(models: abc.Sequence[str], known: dict) -> dict:
    """Returns the named methods, always with the simple baseline."""
    every = ALONE | COMPARED
    if not models or set(models).difference(every):
        raise ValueError(f"Expected models from {tuple(every)}")
    lost = sorted(set(models).difference(known))
    if lost:
        raise ValueError(f"{lost[0]} needs series without the event")
    return {
        name: known[name] for name in dict.fromkeys(["before_after", *models])
    }


def _own(recipe: abc.Callable) -> abc.Callable:
    return lambda case: _forecast(case, recipe)


def lineup(models, compared: bool) -> dict[str, abc.Callable]:
    """Returns the methods to try, always with the simple baseline."""
    known = ALONE | (COMPARED if compared else {})
    if models is None:
        return known
    if not isinstance(models, abc.Mapping):
        return _picked(models, known)
    if not models or not all(map(callable, models.values())):
        raise ValueError("Expected a mapping of names to forecast models")
    own = {name: _own(recipe) for name, recipe in models.items()}
    return {"before_after": before_after, **own}
