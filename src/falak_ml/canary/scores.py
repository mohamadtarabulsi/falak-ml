# SPDX-License-Identifier: SUL-1.0
"""Out-of-fold scores for shuffled outcomes and conditional quantiles."""

from collections import abc
import dataclasses
import decimal
import math
import statistics

from scipy import stats

from falak_ml.conformal import quantile_levels

Labels = tuple[int, ...]
Values = tuple[decimal.Decimal, ...]
QuantileFit = abc.Callable[[Values], abc.Sequence[quantile_levels.Grid]]


def auc_score(labels: Labels, scores: abc.Sequence[float]) -> float:
    """Computes rank AUC with midranks for tied scores.

    Args:
        labels: Both binary classes.
        scores: Aligned scores with higher values favoring class one.

    Returns:
        Positive-negative concordance, counting ties as one half.

    Raises:
        ValueError: Missing class, misalignment or invalid input.
    """
    if (
        set(labels) != {0, 1}
        or len(labels) != len(scores)
        or not all(map(math.isfinite, scores))
    ):
        raise ValueError("Expected finite scores and both binary classes")
    positives = sum(map(int, labels))
    ranks = stats.rankdata(scores)
    total = math.fsum(rank for rank, label in zip(ranks, labels) if label)
    return (total - positives * (positives + 1) / 2) / (
        positives * (len(labels) - positives)
    )


def _loss_limit(
    baseline: abc.Sequence[float], model: abc.Sequence[float], z_score: float
) -> float:
    # The reference alone has zero variance for balanced binary labels.
    gaps = [ref - loss for ref, loss in zip(baseline, model, strict=True)]
    error = statistics.stdev(gaps) / math.sqrt(len(gaps))
    return statistics.mean(baseline) - z_score * error


@dataclasses.dataclass(frozen=True)
class BinaryScore:
    """Binary control and one-sided bounds.

    Attributes:
        auc: Rank concordance on shuffled outcomes.
        brier: Mean squared probability error.
        auc_ceiling: Largest allowed concordance.
        brier_floor: Smallest allowed probability loss.
    """

    auc: float
    brier: float
    auc_ceiling: float
    brier_floor: float


def binary_score(
    labels: Labels, probabilities: abc.Sequence[float], z_score: float
) -> BinaryScore:
    """Compares predictions to chance AUC and prevalence-only Brier loss.

    The AUC threshold uses the null variance for independent, untied ranks.
    The Brier threshold uses paired loss differences on the same rows.

    Args:
        labels: Shuffled binary outcomes.
        probabilities: Out-of-fold probabilities in input order.
        z_score: Number of standard errors for each bound.

    Returns:
        The observed scores and null thresholds for this draw.

    Raises:
        ValueError: Invalid probabilities, allowance or labels.
    """
    if not math.isfinite(z_score) or z_score <= 0:
        raise ValueError("Expected a positive allowance")
    if not all(0 <= value <= 1 for value in probabilities):
        raise ValueError("Expected probabilities in [0, 1]")
    auc = auc_score(labels, probabilities)
    prevalence = sum(map(int, labels)) / len(labels)
    count = len(labels)
    positives = sum(map(int, labels))
    error = math.sqrt((count + 1) / (12 * positives * (count - positives)))
    losses = [
        (float(prediction) - int(label)) ** 2
        for prediction, label in zip(probabilities, labels, strict=True)
    ]
    baseline = [(prevalence - int(label)) ** 2 for label in labels]
    return BinaryScore(
        auc,
        statistics.mean(losses),
        0.5 + z_score * error,
        _loss_limit(baseline, losses, z_score),
    )


def _pinball(value: decimal.Decimal, grid: quantile_levels.Grid) -> float:
    quantile_levels.central_band(grid)
    losses = []
    for level, forecast in grid.items():
        error = value - forecast
        losses.append((level - int(error < 0)) * error)
    loss = float(statistics.mean(losses))
    if not math.isfinite(loss):
        raise ValueError("Nonfinite pinball loss")
    return loss


@dataclasses.dataclass(frozen=True)
class QuantileControl:
    """Paired continuous outcomes and two out-of-fold training callbacks.

    Attributes:
        values: Finite outcomes in the same order as the binary labels.
        fit: Produces one seven-level grid for each shuffled outcome.
        baseline: Reference model evaluated on the same splits and shuffle.
    """

    values: Values
    fit: QuantileFit
    baseline: QuantileFit

    def score(
        self, order: abc.Sequence[int], z_score: float
    ) -> tuple[float, float]:
        """Compares mean pinball loss to the shuffled reference.

        Each row receives equal weight, as does each of the seven levels.

        Args:
            order: Source row indices for the current draw.
            z_score: Number of standard errors of paired loss gaps.

        Returns:
            Mean loss and its lower threshold.

        Raises:
            IndexError: A source index falls outside the outcome sequence.
            ValueError: Invalid inputs or a misaligned forecast sequence.
        """
        values = tuple(self.values[row] for row in order)
        if (
            len(values) < 2
            or not all(
                isinstance(value, decimal.Decimal) and value.is_finite()
                for value in values
            )
            or z_score <= 0
            or not math.isfinite(z_score)
        ):
            raise ValueError("Invalid quantile sample or allowance")

        def losses(fit: QuantileFit) -> list[float]:
            """Computes paired losses using the shared targets."""
            return [
                _pinball(value, grid)
                for value, grid in zip(values, fit(values), strict=True)
            ]

        model = losses(self.fit)
        return statistics.mean(model), _loss_limit(
            losses(self.baseline), model, z_score
        )
