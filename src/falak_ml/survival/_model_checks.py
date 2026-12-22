# SPDX-License-Identifier: SUL-1.0
"""Checks a trained SurvivalPredictor on rows that it has not seen."""

from collections import abc
import dataclasses
import functools
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.checks import _case
from falak_ml.checks import _evidence
from falak_ml.checks import _models
from falak_ml.checks import _registry
from falak_ml.forecast import loss_tests
from falak_ml.survival import _clocks
from falak_ml.survival import _curves
from falak_ml.survival import _scores
from falak_ml.survival import _traps

TASK = "survival"
_FEWEST = 100
_GROUPS = 5
_LUCK = 0.05
_RARE = 0.01
_SMALL = 0.05
_SHARED = (
    *("answers", "baseline", "seen", "groups", "order", "alone", "noise"),
    *("irrelevant", "repeat", "missing", "categories", "speed"),
)


@dataclasses.dataclass(frozen=True, eq=False)
class SurvivalCase(_case.TableCase):
    """A trained predictor with rows of which many still run.

    Attributes:
        observed: Entry, duration and event of each row.
        starts: Date at which each row started, if known.
        fitted: What the predictor learned.
    """

    observed: np.ndarray = None
    starts: pd.Series | None = None
    fitted: Any = None

    @functools.cached_property
    def times(self) -> np.ndarray:
        """Times that both the training rows and these rows cover."""
        found = _scores.score_times(self.observed)
        found = found[found <= self.fitted.outcome.times[-1]]
        if len(found) < 2:
            raise ValueError(
                "Too few rows were followed for long enough to test a model"
            )
        return found

    @functools.cached_property
    def curves(self) -> np.ndarray:
        """Predicted curves with one line per row."""
        return self.model.curve(self.data, self.times).to_numpy().T

    @functools.cached_property
    def scores(self) -> list[_case.Score]:
        """Compares the predictor with one curve for every row."""
        same = _curves.kaplan_meier(self.fitted.rows, self.times)
        losses = [
            _scores.row_losses(self.observed, self.times, curves)[self.rows]
            for curves in (self.curves, np.tile(same, (len(self.data), 1)))
        ]
        words = "with one curve for every row"
        return [_case.Score("integrated Brier score", *losses, words)]


def prepare(
    model: Any,
    data: pd.DataFrame,
    training: pd.DataFrame | None,
    settings: _case.Settings,
    options: abc.Mapping[str, Any],
) -> SurvivalCase:
    """Reads the outcomes and leaves the inputs for the checks."""
    _registry.expect(model, TASK, "SurvivalPredictor")
    # The predictor is trained, and only it knows how to read its columns.
    # pylint: disable-next=protected-access
    fitted, clock = model._fitted, model._clock
    starts, outcome = None, clock.columns(data)
    if isinstance(clock, _clocks.Dates):
        clock = clock.covering(data)
        starts = data[clock.start]
        outcome.remove(clock.start)
    used = [item.name for item in fitted.columns if item.role != "ignored"]

    def ask(frame: pd.DataFrame) -> pd.Series:
        """Returns the chance of the event by the middle time."""
        return model.predict_chances(frame, [fitted.middle]).iloc[:, 0]

    return SurvivalCase(
        model=model,
        task=TASK,
        data=data.drop(columns=outcome),
        training=training,
        options=options,
        subject=_models.Subject(model, ask, tuple(used)),
        inputs=tuple(used),
        settings=settings,
        observed=clock.read(data),
        starts=starts,
        fitted=fitted,
    )


def leaks(case: SurvivalCase) -> _registry.Finding:
    """Looks for inputs that were filled in after the fact."""
    found = _traps.find(
        case.data, case.fitted.columns, case.observed, case.starts
    )
    if found:
        return _registry.failed(" ".join(found), _traps.ADVICE)
    return _registry.passed(
        "No input tells on its own when or whether it happened."
    )


def _gaps(case: SurvivalCase) -> pd.DataFrame:
    """Compares chances with what happened among similar rows.

    Returns:
        One line per time and group of rows with similar chances: the average
        chance, the share in which it happened and the chance of such a gap
        by luck.
    """
    answers, weights = _scores.outcomes(case.observed, case.times)
    curves = _scores.conditional(case.observed, case.times, case.curves)
    missed, lines = weights * (answers - curves), []
    for time in case.fitted.times:
        place = np.searchsorted(case.times, time, "right") - 1
        if place < 0 or time > case.times[-1]:
            continue
        order = np.argsort(curves[:, place], kind="stable")
        for rows in np.array_split(order, _GROUPS):
            kept = curves[rows, place]
            seen = _evidence.mean(missed[rows, place], case.clusters(rows))
            # If it happened in no row, the rows alone would claim certainty.
            least = np.sqrt((kept * (1 - kept)).sum()) / len(rows)
            seen = dataclasses.replace(seen, error=max(seen.error, least))
            said = 1 - kept.mean()
            lines.append(
                {
                    "time": time,
                    "said": said,
                    "happened": np.clip(said - seen.value, 0, 1),
                    "luck": min(1.0, 2 * min(seen.above(), seen.below())),
                }
            )
    return pd.DataFrame(lines)


def probabilities(case: SurvivalCase) -> _registry.Finding:
    """Looks for groups in which it happens more or less than predicted."""
    if len(case.data) < _FEWEST:
        return _registry.unknown(
            f"{len(case.data)} rows are too few to compare.",
            f"Test on {_FEWEST} or more rows.",
        )
    table = _gaps(case)
    gaps = (table["said"] - table["happened"]).abs()
    luck = loss_tests.holm(table["luck"].to_numpy())
    doubted = (luck < _LUCK) & (gaps > _SMALL)
    if not doubted.any():
        return _registry.passed(
            "Among rows with similar chances, it happened about as often as "
            f"predicted, {gaps.mean() * 100:.0f} percentage points off on "
            "average."
        )
    worst = table.loc[gaps.where(luck == luck[doubted].min()).idxmax()]
    finding = (
        f"By {case.fitted.clock.words.time(worst.time)}, when it says about "
        f"{worst.said:.0%}, it happened in {worst.happened:.0%}"
    )
    if luck[doubted].min() >= _RARE:
        return _registry.unknown(
            f"{finding}. That could be luck.", "Test on more rows."
        )
    return _registry.failed(
        f"{finding}.",
        "Train again on recent rows, or use the chances only to rank rows.",
    )


def fill() -> None:
    """Adds the checks for models of when something happens."""
    _registry.PREPARE[TASK] = prepare
    _registry.reuse(_SHARED, "regression", TASK)
    for name, title, run in (
        ("leaks", "No input gives the answer away", leaks),
        ("probabilities", "Chances mean what they say", probabilities),
    ):
        _registry.register(name, title, run, tasks=[TASK])
