# SPDX-License-Identifier: SUL-1.0
"""Multiclass decisions and diagnostics for published outcomes."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _validation
from falak_ml.forecast import classification_metrics as metrics
from falak_ml.forecast import confusion
from falak_ml.forecast import scoring
from falak_ml.forecast.anomalies import _Cutoff, _cutoff

_TARGET = ["unique_id", "ds"]


@dataclasses.dataclass(frozen=True)
class ClassificationEvaluation:
    """Grouped diagnostics for forecasts whose labels have been published.

    Attributes:
        scores: Aggregate classification and calibration metrics.
        confusion: Counts by actual class and predicted class.
        classes: One-versus-rest diagnostics for each label.
        reliability: Predicted probabilities and event rates in occupied bins.
        decisions: Released forecasts with actions and costs, if requested.
    """

    scores: pd.DataFrame
    confusion: pd.DataFrame
    classes: pd.DataFrame
    reliability: pd.DataFrame
    decisions: pd.DataFrame | None


def _losses(costs: pd.DataFrame, classes: tuple) -> np.ndarray:
    """Aligns outcome rows by name while preserving the action tie order."""
    if not isinstance(costs, pd.DataFrame) or costs.empty:
        raise ValueError("Expected a nonempty cost table")
    outcomes = metrics.vocabulary(tuple(costs.index))
    lookup = {str(name): idx for idx, name in enumerate(outcomes)}
    if set(lookup) != set(classes):
        raise ValueError("Cost rows must match the probability labels")
    metrics.names(tuple(costs.columns))
    losses = np.column_stack(
        [
            _arrays.numeric(column.to_numpy(), (len(classes),), "costs")
            for _, column in costs.items()
        ]
    )
    if (losses < 0).any():
        raise ValueError("Expected nonnegative costs")
    return losses[[lookup[label] for label in classes]]


def _decide(
    frame: pd.DataFrame, costs: pd.DataFrame, *, historical: bool
) -> pd.DataFrame:
    """Chooses actions from probabilities before consulting any labels."""
    if {"action", "expected_cost", "realized_cost"}.intersection(frame):
        raise ValueError("Action or cost columns already present")
    classes, probabilities = metrics.distributions(frame)
    metrics.encode(frame["prediction"], classes)
    losses = _losses(costs, classes)
    # Roundoff can push a weighted average just beyond the loss range
    # and overflow at the largest representable cost.
    with np.errstate(over="ignore"):
        expected = probabilities @ losses
    expected = expected.clip(losses.min(axis=0), losses.max(axis=0))
    choices = expected.argmin(axis=1)
    rows = frame.assign(
        action=costs.columns.to_numpy()[choices],
        expected_cost=expected[np.arange(len(frame)), choices],
    )
    if historical:
        actual = metrics.encode(frame["actual"], classes)
        rows["realized_cost"] = losses[actual, choices]
    return rows


def class_decisions(frame: pd.DataFrame, costs: pd.DataFrame) -> pd.DataFrame:
    """Minimizes expected cost per forecast, without using observed outcomes.

    Args:
        frame: Live or historical classification forecasts.
        costs: Nonnegative finite loss table indexed by true class, with one
            column per possible action. Ties favor the first action column.
            Action names may differ from classes.

    Returns:
        A copy with action and expected_cost. Prediction stays unchanged.

    Raises:
        ValueError: For invalid forecast rows, costs or action names.
    """
    scoring.check_times(frame, history=False)
    if frame.empty:
        raise ValueError("Expected a nonempty forecast table")
    metrics.check_targets(frame)
    return _decide(frame, costs, historical=False)


def _published(
    frame: pd.DataFrame,
    labels: pd.DataFrame | None,
    cutoff: pd.Timestamp,
    *,
    allow_empty: bool = False,
) -> pd.DataFrame:
    """Checks the release schedule before examining any outcome values."""
    scoring.check_times(frame, history=False)
    metrics.check_targets(frame)
    if labels is None:
        if not {"actual", "available_at"}.issubset(frame):
            raise ValueError("Supply actual and available_at or a label table")
        source = frame
    else:
        if (
            {"actual", "available_at"}.intersection(frame)
            or not isinstance(labels, pd.DataFrame)
            or not labels.columns.is_unique
            or not {*_TARGET, "y", "available_at"}.issubset(labels)
        ):
            raise ValueError("Expected a separate, unambiguous label table")
        source = labels.reset_index(drop=True)
        if pd.api.types.infer_dtype(
            source["unique_id"]
        ) != pd.api.types.infer_dtype(frame["unique_id"]):
            raise ValueError("Expected matching unique_id types")
        if (
            source[_TARGET].isna().any().any()
            or source.duplicated(_TARGET).any()
        ):
            raise ValueError("Missing or duplicate label keys")
    for key in ("ds", "available_at"):
        column = source[key]
        if (
            column.dtype.kind != "M"
            or column.dt.tz is not None
            or column.isna().any()
        ):
            raise ValueError(f"Expected timezone-naive UTC datetimes in {key}")
    if (source["ds"] > source["available_at"]).any():
        raise ValueError("available_at precedes ds")
    released = source["available_at"] < cutoff
    if labels is None:
        schedule = frame[[*_TARGET, "available_at"]].drop_duplicates()
        if schedule.duplicated(_TARGET).any():
            raise ValueError("Conflicting release times for one target")
        selected = frame.loc[released]
    else:
        truth = source.loc[released, [*_TARGET, "y", "available_at"]]
        selected = frame.reset_index(drop=True).merge(
            truth.rename(columns={"y": "actual"}),
            how="inner",
            on=_TARGET,
            validate="m:1",
        )
    if selected.empty and not allow_empty:
        raise ValueError("No matching labels released before as_of")
    return selected


def _bins(
    probabilities: np.ndarray, observed: np.ndarray, edges: np.ndarray
) -> list[dict]:
    """Collects empirical frequencies in nonempty equal-width bins."""
    bucket = np.searchsorted(edges, probabilities, side="right")
    counts = np.bincount(bucket)
    totals = np.bincount(bucket, weights=probabilities)
    hits = np.bincount(bucket, weights=observed)
    size = len(edges) + 1
    return [
        {
            "bin": idx,
            "left": idx / size,
            "right": (idx + 1) / size,
            "n": counts[idx],
            "mean_probability": totals[idx] / counts[idx],
            "observed_rate": hits[idx] / counts[idx],
            "absolute_gap": abs(totals[idx] - hits[idx]) / counts[idx],
        }
        for idx in np.flatnonzero(counts)
    ]


def _report(
    frame: pd.DataFrame,
    by: tuple[str, ...],
    edges: np.ndarray,
    decisions: pd.DataFrame | None,
) -> ClassificationEvaluation:
    """Reuses validated group matrices across all statistics."""
    scores, classes, pairs, reliability = [], [], [], []
    for group, labels, truth, predicted, matrix in metrics.groups(frame, by):
        summary = metrics.scores_for_group(truth, predicted, matrix)
        pairs.extend(
            {**group, **pair}
            for pair in confusion.pair_rows(labels, truth, predicted)
        )
        errors = []
        for idx, row in enumerate(
            confusion.class_rows(labels, truth, predicted)
        ):
            probabilities = matrix[:, idx]
            observed = truth == idx
            stats = _bins(probabilities, observed, edges)
            reliability.extend(
                {**group, "label": row["label"], **item} for item in stats
            )
            error = sum(item["n"] * item["absolute_gap"] for item in stats)
            errors.append(error / len(truth))
            classes.append(
                {
                    **group,
                    **row,
                    "ece": errors[-1],
                    "brier": np.mean((probabilities - observed) ** 2),
                }
            )
        scores.append({**group, **summary, "macro_ece": np.mean(errors)})
    if decisions is not None:
        keys = ("model", *by)
        for result, idx in zip(
            scores, scoring.positions(decisions, keys).values(), strict=True
        ):
            for name in ("expected_cost", "realized_cost"):
                costs = decisions[name].to_numpy()[idx]
                largest = costs.max()
                result[f"mean_{name}"] = (
                    (costs / largest).mean() * largest if largest else 0.0
                )
    return ClassificationEvaluation(
        pd.DataFrame(scores),
        pd.DataFrame(pairs),
        pd.DataFrame(classes),
        pd.DataFrame(reliability),
        decisions,
    )


def evaluate_classification(
    frame: pd.DataFrame,
    *,
    as_of: _Cutoff,
    labels: pd.DataFrame | None = None,
    by: tuple[str, ...] = (),
    bins: int = 10,
    costs: pd.DataFrame | None = None,
) -> ClassificationEvaluation:
    """Evaluates class forecasts against outcomes released before a cutoff.

    Args:
        frame: Historical forecasts with actual and available_at, or live
            forecasts paired with a separate label table.
        as_of: Exclusive release cutoff as a timezone-naive UTC timestamp.
        labels: Optional table of unique_id, ds, y and available_at. Include
            at most one outcome per series and target date. Forecasts with
            no matching outcome are skipped.
        by: Additional grouping keys from unique_id, horizon and origin.
        bins: Number of equal-width bins per class, from 1 through 10000.
        costs: Optional table accepted by class_decisions.

    Returns:
        Aggregate scores, per-class results, confusion counts, calibration
        bins and optional cost-minimizing decisions for the released subset.

    Raises:
        ValueError: For invalid data, conflicting labels or no eligible rows.
    """
    bins = _validation.positive(bins, "bins")
    if bins > 10000:
        raise ValueError("Use at most 10000 probability bins")
    published = _published(frame, labels, _cutoff(as_of))
    decisions = (
        None if costs is None else _decide(published, costs, historical=True)
    )
    return _report(published, by, np.arange(1, bins) / bins, decisions)
