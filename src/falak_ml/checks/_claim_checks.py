# SPDX-License-Identifier: SUL-1.0
"""Checks whether chances and ranges mean what they say."""

import decimal

import numpy as np

from falak_ml.calibration import beta
from falak_ml.calibration import isotonic
from falak_ml.checks import _case
from falak_ml.checks import _evidence
from falak_ml.checks import _registry
from falak_ml.forecast import loss_tests
from falak_ml.forecast._past_words import plural

_FEWEST = 100
_FOLDS = 5
_BINS = 50
_SHOWN = 10
# Chances this close to the truth, on average, don't need a correction.
_SMALL_GAP = 0.02
_LUCK = 0.05
_SMALL = 0.05
_ISOTONIC_FROM = 5000
_MOST_SLOPE = 20.0


def _bins(chances: np.ndarray, happened: np.ndarray) -> list[isotonic.Bin]:
    """Summarizes chances and outcomes in groups of similar chances."""
    order = np.argsort(chances, kind="stable")
    return [
        isotonic.Bin(
            index,
            decimal.Decimal(str(float(np.clip(chances[rows].mean(), 0, 1)))),
            decimal.Decimal(str(float(happened[rows].mean()))),
            len(rows),
        )
        for index, rows in enumerate(np.array_split(order, _BINS))
        if len(rows)
    ]


def _corrected(chances, happened, folds) -> np.ndarray:
    """Corrects each fold with a map learned from the other folds."""
    found = np.empty(len(chances))
    for fold in np.unique(folds):
        rows = folds == fold
        change = beta.fit_calibrator(
            _bins(chances[~rows], happened[~rows]),
            isotonic_from=_ISOTONIC_FROM,
            max_slope=_MOST_SLOPE,
        )
        distinct, places = np.unique(chances[rows], return_inverse=True)
        mapped = [
            float(change.apply(decimal.Decimal(str(float(value)))))
            for value in np.clip(distinct, 0, 1)
        ]
        found[rows] = np.array(mapped)[places]
    return found


def _folds(clusters: list[np.ndarray], count: int) -> np.ndarray:
    """Keeps rows of one customer or date in the same fold."""
    codes = clusters[0] if clusters else np.arange(count)
    places = np.random.default_rng(0).permutation(codes.max() + 1)
    return places[codes] % _FOLDS


def _worst(chances: np.ndarray, happened: np.ndarray) -> str:
    """Quotes the clearest gap between a chance and what happened."""
    order = np.argsort(chances, kind="stable")
    parts = np.array_split(order, _SHOWN)
    said = np.array([chances[rows].mean() for rows in parts])
    truth = np.array([happened[rows].mean() for rows in parts])
    noise = np.sqrt(np.clip(said * (1 - said), 0.01, None))
    worst = int(np.argmax(np.abs(said - truth) / noise))
    return (
        f"When it says about {said[worst]:.0%}, it happens "
        f"{truth[worst]:.0%} of the time"
    )


def _corrections(case: _case.TableCase) -> list[tuple]:
    """Corrects the chances of each class on rows left out of the correction.

    Returns:
        For each class the chance that the gain is luck, the average change,
        the position of the class, its chances and whether it happened.
    """
    clusters = case.clusters(case.rows)
    folds = _folds(clusters, len(case.rows))
    values = np.clip(case.outputs.values[case.rows], 0, 1)
    actual = case.actual[case.rows]
    # With two classes the chances of one say everything about the other.
    classes = range(1 if len(case.labels) == 2 else 0, len(case.labels))
    found = []
    for index in classes:
        chances, happened = values[:, index], (actual == index).astype(float)
        fixed = _corrected(chances, happened, folds)
        gained = (chances - happened) ** 2 - (fixed - happened) ** 2
        chance = _evidence.mean(gained, clusters).above()
        gap = np.abs(fixed - chances).mean()
        found.append((chance, gap, index, chances, happened))
    return found


def probabilities(case: _case.TableCase) -> _registry.Finding:
    """Tests whether corrected chances are clearly better."""
    if case.outputs.sure:
        return _registry.unknown(
            "The model names a class without a chance.",
            "Test its predict_proba, or predictions with one column per class.",
        )
    if len(case.rows) < _FEWEST:
        count = plural(len(case.rows), "row")
        return _registry.unknown(
            f"{count} are too few to count.",
            f"Test on {_FEWEST} or more rows.",
        )
    found = _corrections(case)
    adjusted = loss_tests.holm(np.array([item[0] for item in found]))
    wrong = [
        item
        for item, chance in zip(found, adjusted)
        if chance < _LUCK and item[1] >= _SMALL_GAP
    ]
    if wrong:
        _, gap, index, chances, happened = max(wrong, key=lambda item: item[1])
        return _registry.failed(
            f"{_worst(chances, happened)} (class {case.labels[index]!r}). "
            f"The average gap is {gap * 100:.0f} percentage points.",
            "Correct the chances on held-out rows, for example with "
            "falak_ml.calibration.beta, before acting on them.",
        )
    gap = max(item[1] for item in found)
    return _registry.passed(
        "A correction would not clearly help. It would move chances by "
        f"{gap * 100:.1f} percentage points on average."
    )


def ranges(case: _case.TableCase) -> _registry.Finding:
    """Counts how often ranges held the answer."""
    outputs = case.outputs
    if outputs.lower is None or outputs.upper is None:
        return _registry.unknown(
            "The model gives no ranges.",
            "Return a table with prediction, lower and upper to test them.",
        )
    lower, upper = outputs.lower[case.rows], outputs.upper[case.rows]
    held = (lower <= case.actual[case.rows]) & (case.actual[case.rows] <= upper)
    return held_often(
        held,
        case.settings.level,
        case.clusters(case.rows),
        int(np.sum(lower > upper)),
    )


def held_often(
    held: np.ndarray, level: float, clusters: list[np.ndarray], crossed: int
) -> _registry.Finding:
    """Compares the share of outcomes inside ranges with the claim.

    Args:
        held: Whether each range held the outcome.
        level: Share that should be inside.
        clusters: Ways to group rows that go together.
        crossed: Number of ranges that end below their start.
    """
    if crossed:
        count = plural(crossed, "range")
        return _registry.failed(
            f"{count} end below their start.",
            "Check that lower and upper aren't swapped.",
        )
    if len(held) < _FEWEST // 2:
        count = plural(len(held), "range")
        return _registry.unknown(
            f"{count} are too few to count misses.",
            f"Test on {_FEWEST // 2} or more rows.",
        )
    share = float(held.mean())
    count = plural(len(held), "outcome")
    finding = f"They held {share:.0%} of {count} and claim {level:.0%}"
    found = _evidence.mean(held.astype(float), clusters)
    missing = level - share
    if missing > _SMALL:
        if found.below(level) < _LUCK:
            return _registry.failed(
                f"{finding}. They are too narrow.",
                "Widen them on held-out rows, for example with "
                "falak_ml.conformal.",
            )
        return _registry.unknown(
            f"{finding}. That could still be bad luck.", "Test on more rows."
        )
    if -missing > _SMALL and found.above(level) < _LUCK:
        finding += ", so they are wider than they need to be"
    return _registry.passed(f"{finding}.")
