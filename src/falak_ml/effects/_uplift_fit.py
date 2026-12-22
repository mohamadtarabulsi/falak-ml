# SPDX-License-Identifier: SUL-1.0
"""Compares models of the effect per row on rows they have not seen."""

import dataclasses
import time

import joblib
import numpy as np
import pandas as pd

from falak_ml.effects import _effect_methods
from falak_ml.effects import _nuisances
from falak_ml.effects import _scores
from falak_ml.effects import _simplex
from falak_ml.effects import _uplift_learners
from falak_ml.tables import _encoding

_INNER_FOLDS = 3


@dataclasses.dataclass(frozen=True, eq=False)
class Held:
    """Effects expected by each model for rows it was not trained on.

    Attributes:
        kept: Positions of the rows with counterparts in the other group.
        pulls: Noisy effect per row, right on average, for scoring.
        expected: One column per model.
        folds: Fold of each row.
        failures: Reason for each model that could not be trained.
        seconds: Training time by model.
    """

    kept: np.ndarray
    pulls: np.ndarray
    expected: pd.DataFrame
    folds: np.ndarray
    failures: dict[str, str]
    seconds: dict[str, float]

    def gains(self, guesses: np.ndarray) -> np.ndarray:
        """Returns how much closer each row is than with one effect for all."""
        same = self.expected["same_for_all"].to_numpy()
        return (self.pulls - same) ** 2 - (self.pulls - guesses) ** 2


def lesson(rows, encoder, guesses, share) -> _uplift_learners.Lesson:
    """Prepares training rows whose guesses come from other rows."""
    if share is not None:
        guesses = dataclasses.replace(guesses, chance=share)
    comparison = _scores.Comparison(rows, guesses)
    pulls = _scores.pulls(
        comparison, guesses.untreated, guesses.treated, guesses.chance
    )
    return _uplift_learners.Lesson(
        encoder.transform(rows.frame),
        rows.treatment,
        rows.outcome,
        guesses,
        pulls,
    )


def _fold(rows, share, learners, models, train, test):
    """Trains every model on one part and predicts the rest."""
    seen, held = rows.take(train), rows.take(test)
    encoder = _encoding.Encoder(rows.columns).fit(seen.frame)
    guesses = _nuisances.guess(seen, learners, seen.split(_INNER_FOLDS, 0))
    known = None if share is None else share[train]
    taught = lesson(seen, encoder, guesses, known)
    inputs = encoder.transform(held.frame)
    found, failures, seconds = {}, {}, {}
    for name, model in models.items():
        start = time.perf_counter()
        try:
            found[name] = model.fit(taught).predict(inputs)
        except (ValueError, ImportError, RuntimeError) as error:
            failures[name] = f"{type(error).__name__}: {error}"
        seconds[name] = time.perf_counter() - start
    return found, failures, seconds


def measure(rows, guesses, share):
    """Measures each row's effect, with noise that averages out.

    Returns:
        The guesses with the known chance of treatment, which rows have
        counterparts in the other group, and one effect per row.
    """
    if share is not None:
        guesses = dataclasses.replace(guesses, chance=share)
    edge = _effect_methods.EDGE
    kept = (guesses.chance >= edge) & (guesses.chance <= 1 - edge)
    pulls = _scores.pulls(
        _scores.Comparison(rows, guesses),
        guesses.untreated,
        guesses.treated,
        guesses.chance,
    )
    return guesses, kept, pulls


def compare(rows, share, learners, models, folds, jobs):
    """Predicts the effect in each row with models trained on other rows.

    Returns:
        The held-out effects and the guesses for all rows, which later train
        the final model.
    """
    splits = rows.split(folds, 0)
    guesses = _nuisances.guess(rows, learners, splits, jobs)
    guesses, kept, pulls = measure(rows, guesses, share)
    _effect_methods.check(rows, kept, folds)
    done = joblib.Parallel(jobs)(
        joblib.delayed(_fold)(rows, share, learners, models, train, test)
        for train, test in splits
    )
    failures = {}
    for _, failed, _ in done:
        failures |= failed
    names = [name for name in models if name not in failures]
    expected = pd.DataFrame(0.0, index=range(len(rows)), columns=names)
    codes = np.empty(len(rows), int)
    for fold, ((_, test), (found, _, _)) in enumerate(zip(splits, done)):
        codes[test] = fold
        for name in names:
            expected.iloc[test, expected.columns.get_loc(name)] = found[name]
    seconds = {name: sum(times[name] for *_, times in done) for name in names}
    # Rows without a counterpart can't tell whether a model is right.
    held = Held(
        np.flatnonzero(kept),
        pulls[kept],
        expected[kept].reset_index(drop=True),
        codes[kept],
        failures,
        seconds,
    )
    return held, guesses


def _weights(pulls: np.ndarray, expected: pd.DataFrame) -> np.ndarray:
    return _simplex.weights(expected.to_numpy(), pulls)


def blend(held: Held) -> np.ndarray:
    """Mixes the models with weights chosen on the other folds."""
    result = np.empty(len(held.pulls))
    for fold in np.unique(held.folds):
        here = held.folds == fold
        share = _weights(held.pulls[~here], held.expected[~here])
        result[here] = held.expected[here].to_numpy() @ share
    return result


def final_weights(held: Held, chosen: str) -> dict[str, float]:
    """Returns the models to train on every row and their weights.

    Args:
        held: Held-out effects of the single models.
        chosen: Name of the best one, or blend.
    """
    if chosen != "blend":
        return {chosen: 1.0}
    shares = _weights(held.pulls, held.expected)
    return {
        name: float(share)
        for name, share in zip(held.expected, shares)
        if share > 0
    }


def pick(held: Held) -> tuple[str, np.ndarray]:
    """Chooses the best model, and for each fold the best on other folds.

    The second result scores the choice itself, so that a model picked for
    its luck does not look better than it is.
    """
    gains = pd.DataFrame(
        {
            name: held.gains(held.expected[name].to_numpy())
            for name in held.expected
        }
    )
    honest = np.empty(len(held.pulls))
    for fold in np.unique(held.folds):
        here = held.folds == fold
        best = gains[~here].mean().idxmax()
        honest[here] = held.expected.loc[here, best]
    best = str(gains.mean().idxmax())
    return best, honest
