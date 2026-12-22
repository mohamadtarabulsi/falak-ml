# SPDX-License-Identifier: SUL-1.0
"""Per-class diagnostics on historical categorical forecasts."""

from collections import abc
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import classification_metrics


def class_report(
    frame: pd.DataFrame, *, by: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Scores one class against the others for every forecast group.

    Args:
        frame: Historical forecasts accepted by classification_scores.
        by: Extra grouping columns drawn from unique_id, origin and horizon.

    Returns:
        One row per model, group and label, including unobserved labels.
        Support counts actual occurrences. Precision, recall and F1 are
        missing if their respective denominators vanish. Labels are strings
        from the probability columns.
    """
    rows = []
    for group, labels, truth, predicted, _ in classification_metrics.groups(
        frame, by
    ):
        rows.extend(
            {**group, **row} for row in class_rows(labels, truth, predicted)
        )
    return pd.DataFrame(rows)


def confusion_matrix(
    frame: pd.DataFrame, *, by: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Counts actual and predicted label pairs in long format.

    Args:
        frame: Historical forecasts accepted by classification_scores.
        by: Extra grouping columns drawn from unique_id, origin and horizon.

    Returns:
        One row per model, group and ordered pair of labels, including
        pairs with zero observations. Labels are strings from the probability
        columns. Pivot on actual and prediction to display a matrix.
    """
    rows = []
    for group, labels, truth, predicted, _ in classification_metrics.groups(
        frame, by
    ):
        rows.extend(
            {**group, **row} for row in pair_rows(labels, truth, predicted)
        )
    return pd.DataFrame(rows)


def class_rows(
    labels: tuple[str | int, ...], truth: np.ndarray, predicted: np.ndarray
) -> abc.Iterator[dict[str, Any]]:
    """Yields per-class metrics for one validated forecast group."""
    hits = np.bincount(truth[truth == predicted], minlength=len(labels))
    support = np.bincount(truth, minlength=len(labels))
    assigned = np.bincount(predicted, minlength=len(labels))
    for label, tp, observed, count in zip(labels, hits, support, assigned):
        total = count + observed
        yield {
            "label": label,
            "n": len(truth),
            "support": observed,
            "n_predicted": count,
            "tp": tp,
            "fp": count - tp,
            "fn": observed - tp,
            "tn": len(truth) - total + tp,
            "precision": tp / count if count else np.nan,
            "recall": tp / observed if observed else np.nan,
            "f1": 2 * tp / total if total else np.nan,
        }


def pair_rows(
    labels: tuple[str | int, ...], truth: np.ndarray, predicted: np.ndarray
) -> abc.Iterator[dict[str, Any]]:
    """Yields confusion counts for one validated forecast group."""
    size = len(labels)
    counts = np.bincount(truth * size + predicted, minlength=size * size)
    for index, count in enumerate(counts):
        actual, estimate = divmod(index, size)
        yield {
            "actual": labels[actual],
            "prediction": labels[estimate],
            "n": count,
        }
