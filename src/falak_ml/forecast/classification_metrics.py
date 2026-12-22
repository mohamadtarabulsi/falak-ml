# SPDX-License-Identifier: SUL-1.0
"""Label encoding and scoring for nominal forecasts."""

from collections import abc
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import scoring


def vocabulary(classes: abc.Sequence[str | int]) -> tuple[str | int, ...]:
    """Requires a fixed class vocabulary, independent of future observations."""
    if (
        isinstance(classes, str)
        or not isinstance(classes, abc.Sequence)
        or len(classes) < 2
    ):
        raise ValueError("Supply at least two classes")
    return names(classes)


def names(classes: abc.Sequence[str | int]) -> tuple[str | int, ...]:
    """Checks distinct nonempty text or integer labels in a named axis."""
    if all(
        isinstance(c, (int, np.integer))
        and not isinstance(c, (bool, np.timedelta64))
        for c in classes
    ):
        classes = tuple(int(c) for c in classes)
    elif not all(
        isinstance(c, str) and c and c.strip() == c and c.isprintable()
        for c in classes
    ):
        raise ValueError("Use only text labels or only integer classes")
    if len(set(classes)) != len(classes):
        raise ValueError("Duplicate classes")
    return tuple(classes)


def _token(label: object) -> str:
    """Handles integer-valued floats with a missing future suffix."""
    if isinstance(label, (float, np.floating)):
        if not label.is_integer() or abs(label) >= 2**53:
            raise ValueError("Expected exact integer labels")
        return str(int(label))
    if isinstance(label, (str, int, np.integer)) and not isinstance(
        label, (bool, np.timedelta64)
    ):
        return str(label)
    raise ValueError("Expected text or integer labels")


def encode(
    labels: pd.Series, classes: tuple[str | int, ...], *, future: bool = False
) -> np.ndarray:
    """Maps labels to indices while preserving a missing future suffix."""
    lookup = {str(label): index for index, label in enumerate(classes)}
    codes = np.empty(len(labels))
    for index, label in enumerate(labels):
        if (
            future
            and pd.api.types.is_scalar(label)
            and (pd.isna(label) or label == "")
        ):
            codes[index] = np.nan
            continue
        token = _token(label)
        if isinstance(classes[0], int) and token.endswith(".0"):
            token = token[:-2]
        if token not in lookup:
            raise ValueError(
                f"{labels.name} label {token!r} missing from classes"
            )
        codes[index] = lookup[token]
    return codes if future else codes.astype(int)


def probabilities(values: np.ndarray, rows: int, count: int) -> np.ndarray:
    """Validates a dense probability matrix, allowing float32 roundoff."""
    if np.ma.is_masked(values):
        raise ValueError("Masked class probabilities")
    values = np.asarray(values)
    if values.shape != (rows, count) or values.dtype.kind not in "fiu":
        raise ValueError("Expected one numeric probability per row and class")
    with np.errstate(over="ignore"):
        values = values.astype(float)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
        or not np.allclose(values.sum(axis=1), 1, rtol=1e-6, atol=0)
    ):
        raise ValueError(
            "Class probabilities must lie in [0, 1] and sum to one"
        )
    return values / values.sum(axis=1, keepdims=True)


def scores_for_group(
    actual: np.ndarray, predicted: np.ndarray, probs: np.ndarray
) -> dict[str, float]:
    """Computes empirical scores without counting absent classes as misses."""
    count = probs.shape[1]
    correct = predicted == actual
    hits = np.bincount(actual[correct], minlength=count)
    observed = np.bincount(actual, minlength=count)
    assigned = np.bincount(predicted, minlength=count)
    supported = observed > 0
    total = observed + assigned
    present = total > 0
    target = (actual[:, None] == np.arange(count)).astype(float)
    confidence = probs[np.arange(len(probs)), actual]
    return {
        "n": len(predicted),
        "accuracy": correct.mean(),
        "balanced_accuracy": (hits[supported] / observed[supported]).mean(),
        "macro_f1": (2 * hits[present] / total[present]).mean(),
        "log_loss": -np.log(confidence.clip(min=np.finfo(float).eps)).mean(),
        "brier": np.square(probs - target).sum(axis=1).mean(),
    }


def distributions(
    frame: pd.DataFrame,
) -> tuple[tuple[str | int, ...], np.ndarray]:
    """Reads the ordered probability columns after frame validation."""
    columns = [c for c in frame if isinstance(c, str) and c.startswith("prob_")]
    classes = vocabulary([c[5:] for c in columns])
    matrix = probabilities(frame[columns].to_numpy(), len(frame), len(classes))
    return classes, matrix


def check_targets(
    frame: pd.DataFrame, actual: np.ndarray | None = None
) -> None:
    """Checks that each origin has one coherent mapping from leads to dates."""
    keys = ["unique_id", "origin"]
    leads = frame[[*keys, "ds", "horizon"]].drop_duplicates()
    if any(leads.duplicated([*keys, col]).any() for col in ("ds", "horizon")):
        raise ValueError("Conflicting forecast horizons or target dates")
    if actual is not None:
        truth = frame[["unique_id", "ds", "available_at"]].assign(actual=actual)
        if truth.drop_duplicates().duplicated(["unique_id", "ds"]).any():
            raise ValueError("Conflicting actual labels or release times")


def groups(
    frame: pd.DataFrame, by: tuple[str, ...]
) -> abc.Iterator[tuple[Any, ...]]:
    """Validates forecasts and yields each group's labels, codes and scores."""
    if (
        not isinstance(frame, pd.DataFrame)
        or frame.empty
        or not frame.columns.is_unique
        or not isinstance(by, tuple)
        or any(k not in ("unique_id", "origin", "horizon") for k in by)
        or len(set(by)) != len(by)
    ):
        raise ValueError("Expected a nonempty forecast table and unique groups")
    keys = ("model", *by)
    if not {*keys, "actual", "prediction"}.issubset(frame):
        raise ValueError("Missing classification columns")
    if frame[list(keys)].isna().any().any():
        raise ValueError("Missing model names or groups")
    if "origin" in frame:
        scoring.check_times(frame, history=True)
    classes, matrix = distributions(frame)
    actual = encode(frame["actual"], classes)
    if "origin" in frame:
        check_targets(frame, actual)
    predicted = encode(frame["prediction"], classes)
    for loc in scoring.positions(frame, keys).values():
        group = {key: frame[key].iloc[loc[0]] for key in keys}
        yield group, classes, actual[loc], predicted[loc], matrix[loc]


def classification_scores(
    frame: pd.DataFrame, *, by: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Scores predicted labels and probabilities by model.

    Args:
        frame: Nonempty backtest with model, prediction, actual and one
            prob_<label> column for each class.
        by: Extra grouping columns drawn from unique_id, origin and horizon.

    Returns:
        Counts, accuracy, balanced accuracy, macro F1, log loss in nats and
        the multiclass Brier score (sum of squared errors per row).

    Raises:
        ValueError: For ambiguous rows, invalid labels, groups or probabilities.
    """
    return pd.DataFrame(
        [
            {**group, **scores_for_group(actual, predicted, matrix)}
            for group, _, actual, predicted, matrix in groups(frame, by)
        ]
    )
