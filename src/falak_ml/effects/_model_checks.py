# SPDX-License-Identifier: SUL-1.0
"""Checks expected changes on rows that were treated or not since then."""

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
from falak_ml.effects import _learners
from falak_ml.effects import _nuisances
from falak_ml.effects import _reading
from falak_ml.effects import _uplift_curve
from falak_ml.effects import _uplift_fit
from falak_ml.effects import _wording
from falak_ml.effects import uplift
from falak_ml.forecast import loss_tests

TASK = "effects"
_FOLDS = 5
_GROUPS = 5
_LUCK = 0.05
_RARE = 0.01
# Predictions for unseen rows still depend a little on each other.
_SURE = 0.001
_MATCHED = 0.9
_SHARED = (
    *("answers", "seen", "order", "alone", "noise", "irrelevant"),
    *("repeat", "missing", "categories", "speed"),
)
# What to tell about a model that isn't an UpliftPredictor.
_ASKED = (
    *("treatment", "outcome", "random", "share", "cost", "goal"),
    *("treated", "positive", "group", "roles"),
)
_NEEDED = (
    "Say what was done and what it may have changed, as in "
    'options={"treatment": "coupon", "outcome": "spent"}'
)


@dataclasses.dataclass(frozen=True, eq=False)
class EffectCase(_case.TableCase):
    """Expected changes next to what happened with and without treatment.

    Attributes:
        table: Treatment and outcome of each row. Larger is better.
        random: Whether chance alone is said to have decided.
        cost: Cost of treating one row.
        sign: 1 if a larger outcome is better, else -1.
    """

    table: _reading.Reading = None
    random: bool = False
    cost: float = 0.0
    sign: float = 1.0

    def learn(self, predict: abc.Callable) -> Any:
        """Predicts each row from models trained on other rows."""
        rows = self.table.rows
        return predict(
            rows, _learners.lineup(None), rows.split(_FOLDS, 0), jobs=-1
        )

    @functools.cached_property
    def matched(self) -> tuple[np.ndarray, np.ndarray]:
        """Marks rows with counterparts and measures the effect in each."""
        guesses = self.learn(_nuisances.guess)
        rows, share = self.table.rows, self.table.share
        return _uplift_fit.measure(rows, guesses, share)[1:]

    @functools.cached_property
    def used(self) -> np.ndarray:
        """Positions of rows with a counterpart and a usable answer."""
        return np.flatnonzero(self.matched[0] & self.outputs.usable)

    @property
    def pulls(self) -> np.ndarray:
        """Improvement of each used row, noisy but right on average."""
        return self.matched[1][self.used]

    @property
    def expected(self) -> np.ndarray:
        """Improvement that the model expects in each used row."""
        return self.sign * self.outputs.values[self.used, 0]

    def mean(self, values: np.ndarray) -> _evidence.Mean:
        """Averages one number per used row."""
        return _evidence.mean(values, self.clusters(self.used))

    def write(self, value: float) -> str:
        """Writes an improvement in points or in units of the outcome."""
        two = self.table.outcome.two
        text = _wording.number(100 * value if two else value)
        return f"{text} points" if two else text


def _asked(model: Any, options: abc.Mapping[str, Any]):
    """Returns the predictor whose settings describe the question."""
    if isinstance(model, uplift.UpliftPredictor):
        return model
    found = {name: options[name] for name in _ASKED if name in options}
    if not {"treatment", "outcome"} <= found.keys():
        raise ValueError(_NEEDED)
    return uplift.UpliftPredictor(**found)


def _subject(model: Any, settings: _case.Settings) -> _models.Subject:
    """Finds out how to ask the model and which columns it needs."""
    if isinstance(model, uplift.UpliftPredictor):
        # The model is fitted, and only it knows which columns it read.
        # pylint: disable-next=protected-access
        columns = model._state.encoder.columns
        used = [item.name for item in columns if item.role != "ignored"]
        return _models.Subject(model, model.predict, tuple(used))
    found = _models.stored(model) or _models.wrap(model, settings.level)
    if found.ask is None or found.labels:
        raise ValueError(
            "Expected a model or function that returns the change of the "
            "outcome for each row"
        )
    return found


def prepare(
    model: Any,
    data: pd.DataFrame,
    training: pd.DataFrame | None,
    settings: _case.Settings,
    options: abc.Mapping[str, Any],
) -> EffectCase:
    """Reads who was treated and what happened then."""
    # pylint: disable=protected-access
    asked, subject = _asked(model, options), _subject(model, settings)
    question = asked._question
    if model is asked:
        # New rows can hold the two values in any order.
        fitted = model._state.table
        question = dataclasses.replace(
            question,
            treated=fitted.treatment.labels[1],
            positive=fitted.outcome.labels[1] if fitted.outcome.two else None,
        )
    key = settings.key or question.group
    question = dataclasses.replace(question, group=key)
    frame = question.load(data)
    table = _reading.read(question, frame, asked._random)
    rows = dataclasses.replace(
        table.rows, outcome=asked._sign * table.rows.outcome
    )
    if not rows.two:
        raise ValueError(
            f"Expected two values in {question.treatment!r}, not amounts"
        )
    names = settings.inputs or subject.names or tuple(question.inputs(frame))
    return EffectCase(
        model=model,
        task=TASK,
        data=frame.iloc[table.kept].reset_index(drop=True),
        training=training,
        options=options,
        subject=subject,
        inputs=tuple(names),
        settings=dataclasses.replace(settings, key=key),
        table=dataclasses.replace(table, rows=rows),
        random=asked._random,
        cost=asked._cost,
        sign=asked._sign,
    )


def chance(case: EffectCase) -> _registry.Finding:
    """Looks for a rule behind the treatment, or for missing counterparts."""
    treated, share = case.table.rows.treatment, case.table.share
    if not case.random:
        found = float(case.matched[0].mean())
        finding = f"{found:.0%} of the rows have counterparts"
        if found < _MATCHED:
            return _registry.failed(
                f"{finding}.",
                "Ask the model only about kinds of rows that were seen both "
                "with and without treatment.",
            )
        return _registry.passed(
            f"{finding}. No check can tell whether a reason for the "
            "treatment is missing from the columns."
        )
    clusters = case.clusters(np.arange(len(treated)))
    off = _evidence.mean(treated - share, clusters)
    if 2 * min(off.above(), off.below()) < _SURE:
        return _registry.failed(
            f"{treated.mean():.1%} of the rows were treated, and it should "
            f"have been {share.mean():.1%}.",
            "Find out which rows are missing before you trust any result.",
        )
    luck = [
        _evidence.mean((treated - share) * (column - share), clusters).above()
        for column in case.learn(_nuisances.guess_treatment).T
    ]
    if loss_tests.holm(np.array(luck)).min() < _SURE:
        return _registry.failed(
            "The inputs predict who was treated, so chance alone did not "
            "decide.",
            "Find the rule. If every reason for it is a column, fit again "
            "with random=False.",
        )
    return _registry.passed(
        f"{treated.mean():.0%} of the rows were treated, and no input "
        "predicts which."
    )


def ranking(case: EffectCase) -> _registry.Finding:
    """Compares the order of the rows with a random one."""
    pulls, expected = case.pulls, case.expected
    if np.ptp(expected) == 0:
        return _registry.unknown(
            "It expects the same change for every row.",
            "Treat everyone or nobody, or train it on more rows.",
        )
    place = _uplift_curve.places(expected, np.zeros(len(expected)))
    gap = case.mean((place.mean() - place) * (pulls - pulls.mean()))
    high = expected > expected.mean()
    best, rest = (case.write(pulls[rows].mean()) for rows in (high, ~high))
    finding = (
        f"Treatment improved the {high.mean():.0%} it expects most from by "
        f"{best} on average, and the others by {rest}"
    )
    if gap.above() < _LUCK:
        return _registry.passed(f"{finding}.")
    if gap.value > 0:
        return _registry.unknown(
            f"{finding}. That could be luck.",
            "Test on more rows before you choose rows by it.",
        )
    return _registry.failed(
        f"{finding}. A random order is as good.",
        "Treat everyone or nobody, and train it again on recent rows.",
    )


def picks(case: EffectCase) -> _registry.Finding:
    """Compares the chosen rows with treating everyone and nobody."""
    chosen = case.expected > case.cost
    worth = case.pulls - case.cost
    finding = (
        f"Treating the {chosen.mean():.0%} that it picks is worth "
        f"{case.write((worth * chosen).mean())} per row, against "
        f"{case.write(worth.mean())} for everyone and 0 for nobody"
    )
    gaps = [
        case.mean(gap)
        for differs, gap in (
            (not chosen.all(), worth * (chosen - 1.0)),
            (chosen.any(), worth * chosen),
        )
        if differs
    ]
    if max(gap.above() for gap in gaps) < _LUCK:
        return _registry.passed(f"{finding}.")
    if min(gap.value for gap in gaps) > 0:
        return _registry.unknown(
            f"{finding}. That could be luck.", "Test on more rows."
        )
    return _registry.failed(
        f"{finding}.", "Do whichever is worth most, and check the cost."
    )


def sizes(case: EffectCase) -> _registry.Finding:
    """Compares expected with measured changes among similar rows."""
    pulls, expected = case.pulls, case.expected
    order = np.argsort(expected, kind="stable")
    count = _GROUPS if np.ptp(expected) > 0 else 1
    clusters = case.clusters(case.used)
    lines = []
    for rows in np.array_split(order, count):
        off = _evidence.mean(
            pulls[rows] - expected[rows], [codes[rows] for codes in clusters]
        )
        luck = min(1.0, 2 * min(off.above(), off.below()))
        lines.append((expected[rows].mean(), pulls[rows].mean(), luck))
    said, happened, luck = np.array(lines).T
    luck = loss_tests.holm(luck)
    if luck.min() >= _LUCK:
        gap = case.write(np.abs(said - happened).mean())
        return _registry.passed(
            f"Among {count} groups of rows with similar expected changes, the "
            f"measured one is {gap} off on average, no more than by luck."
        )
    worst = int(luck.argmin())
    finding = (
        f"Where it expects an improvement of {case.write(said[worst])}, "
        f"{case.write(happened[worst])} was measured"
    )
    if luck.min() >= _RARE:
        return _registry.unknown(
            f"{finding}. That could be luck.", "Test on more rows."
        )
    return _registry.failed(
        f"{finding}.",
        "Train it again on recent rows, or use it only to rank rows.",
    )


def fill() -> None:
    """Adds the checks for models of whom to treat."""
    _registry.PREPARE[TASK] = prepare
    for name, title, run in (
        ("chance", "Treated rows have fair counterparts", chance),
        ("ranking", "Ranks first those who improve most", ranking),
        ("picks", "Beats treating everyone or nobody", picks),
        ("sizes", "Expected changes have the right size", sizes),
    ):
        _registry.register(name, title, run, tasks=[TASK])
    _registry.reuse(_SHARED, "regression", TASK)
