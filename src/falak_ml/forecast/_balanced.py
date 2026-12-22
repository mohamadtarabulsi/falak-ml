# SPDX-License-Identifier: SUL-1.0
"""Bounded, separable diagnostics for ranking point forecasts."""

import dataclasses
import numbers

import numpy as np
import pandas as pd

from falak_ml.forecast import _lead_weights
from falak_ml.forecast import scoring


@dataclasses.dataclass(frozen=True)
class Ranking:
    """Relative importance of five errors, each between zero and one.

    The defaults give 35% to typical value error, 30% to direction, 10% to
    systematic bias, 15% to large errors and 10% to the weakest lead. Weights
    are relative. Give a component zero weight to omit it from the decision.

    Attributes:
        value: Mean symmetric absolute error (sMAPE divided by 200).
        direction: Share of incorrect up, down or flat predictions.
        bias: Absolute signed mean error within each series and lead,
            scaled symmetrically and averaged in proportion to row counts.
        large_errors: Root mean square of the symmetric errors.
        worst_horizon: Worst lead's mean of value and direction error.
    """

    value: float = 0.35
    direction: float = 0.30
    bias: float = 0.10
    large_errors: float = 0.15
    worst_horizon: float = 0.10

    def __post_init__(self) -> None:
        for name, weight in dataclasses.asdict(self).items():
            if (
                not isinstance(weight, numbers.Real)
                or isinstance(weight, bool)
                or not 0 <= weight <= float(np.finfo(float).max)
            ):
                raise ValueError(
                    f"{name} weight must be finite and nonnegative"
                )
        if not any(dataclasses.astuple(self)):
            raise ValueError("At least one weight must be positive")

    @property
    def weights(self) -> np.ndarray:
        """Returns normalized weights in field order, avoiding sum overflow."""
        weights = np.array(dataclasses.astuple(self), dtype=float)
        weights /= weights.max()
        return weights / weights.sum()


COMPONENTS = tuple(field.name for field in dataclasses.fields(Ranking))


def signed_errors(point, actual):
    """Returns signed symmetric error with the two-zero case defined as zero."""
    scaled = scoring.percentage_errors(point, actual) / 200
    return np.where(point < actual, -scaled, scaled)


@dataclasses.dataclass(frozen=True)
class Groups:
    """Precomputed positions for repeated comparisons of the same targets."""

    pair: np.ndarray
    lead: np.ndarray
    lead_counts: np.ndarray
    weights: np.ndarray | None = None
    rows: pd.DataFrame | None = None

    @classmethod
    def from_rows(cls, frame: pd.DataFrame, horizon_weight=None) -> "Groups":
        """Encodes series-lead pairs and the number of labels at each lead."""
        _, lead, counts = np.unique(
            frame["horizon"].to_numpy(), return_inverse=True, return_counts=True
        )
        pair = (
            frame.reset_index(drop=True)
            .groupby(["unique_id", "horizon"], sort=False, observed=True)
            .ngroup()
            .to_numpy()
        )
        weights = _lead_weights.row_weights(frame, horizon_weight)
        return cls(pair, lead, counts, weights, frame)

    def measure(self, point, actual, reference) -> np.ndarray:
        """Returns one loss per component using only the supplied outcomes."""
        signed = signed_errors(point, actual)
        absolute = np.abs(signed)
        wrong = scoring.wrong_way(point, actual, reference)
        # A positive bias in one series cannot hide a negative bias in another.
        scaled, total = signed, len(point)
        if self.weights is not None:
            relative = self.weights / self.weights.max()
            scaled, total = signed * relative, relative.sum()
        bias = np.abs(np.bincount(self.pair, weights=scaled)).sum() / total
        totals = np.bincount(self.lead, weights=(absolute + wrong) / 2)
        return np.array(
            [
                _lead_weights.mean(absolute, self.weights),
                _lead_weights.mean(wrong, self.weights),
                bias,
                np.sqrt(_lead_weights.mean(signed**2, self.weights)),
                (totals / self.lead_counts).max(),
            ]
        )


def prefix(point, actual, reference, ranking: Ranking) -> np.ndarray:
    """Scores every released prefix within one series and forecast lead.

    Rows are in release order. The first row of the result represents no
    available labels. Columns retain candidate order for deterministic ties.
    """
    signed = signed_errors(point, actual)
    counts = np.arange(1, len(point) + 1)[:, None]
    value = np.abs(signed).cumsum(axis=0) / counts
    direction = (
        scoring.wrong_way(point, actual, reference).cumsum(axis=0) / counts
    )
    bias = np.abs(signed.cumsum(axis=0)) / counts
    large = np.sqrt((signed**2).cumsum(axis=0) / counts)
    worst = (value + direction) / 2
    parts = np.stack((value, direction, bias, large, worst), axis=-1)
    return np.vstack((np.zeros(point.shape[1]), parts @ ranking.weights))
