# SPDX-License-Identifier: SUL-1.0
"""Refits prediction pipelines on shuffled outcomes to screen for leakage.

The limits apply separately to each draw. They do not control the overall
false alarm rate across scores, seeds or shuffle schemes.
"""

from collections import abc
import dataclasses
import math
import random

from falak_ml.canary import scores
from falak_ml.cv import label_block_null

Fit = abc.Callable[[scores.Labels], abc.Sequence[float]]


class LeakageCanaryError(RuntimeError):
    """An out-of-fold score on shuffled data exceeds its null allowance."""


@dataclasses.dataclass(frozen=True)
class Blocks:
    """Optional second null preserving outcome order within blocks.

    Unequal block lengths cycle shorter source blocks and truncate longer
    ones. Use equal lengths to preserve the exact outcome counts.

    Attributes:
        identifiers: One block identifier per observation.
        size: Number of dates per block used to widen null allowances.
        order: Optional within-block chronological sort keys.
    """

    identifiers: abc.Sequence[abc.Hashable]
    size: int
    order: abc.Sequence[float] | None = None


@dataclasses.dataclass(frozen=True)
class Draw:
    """Results of one independent or blocked shuffle.

    Attributes:
        seed: Reproducible random seed.
        arm: Shuffle scheme.
        binary: Binary scores and limits.
        quantiles: Optional pinball loss and minimum allowed loss.
    """

    seed: int
    arm: str
    binary: scores.BinaryScore
    quantiles: tuple[float, float] | None

    def check(self) -> None:
        """Enforces all one-sided limits.

        Raises:
            LeakageCanaryError: At least one score beats its control.
        """
        breaches = []
        if self.binary.auc > self.binary.auc_ceiling:
            breaches.append("AUC")
        if self.binary.brier < self.binary.brier_floor:
            breaches.append("Brier")
        if self.quantiles and self.quantiles[0] < self.quantiles[1]:
            breaches.append("pinball")
        if breaches:
            names = ", ".join(breaches)
            raise LeakageCanaryError(
                f"Shuffled {self.arm} labels beat {names} "
                f"limits at seed {self.seed}"
            )


def _orders(
    count: int, seed: int, blocks: Blocks | None
) -> abc.Iterator[tuple[str, list[int], int]]:
    if blocks is not None:
        if (
            not isinstance(blocks.size, int)
            or isinstance(blocks.size, bool)
            or blocks.size < 1
            or len(blocks.identifiers) != count
            or len(set(blocks.identifiers)) < 2
        ):
            raise ValueError("Expected two or more aligned blocks")
    order = list(range(count))
    generator = random.Random(seed)
    generator.shuffle(order)
    yield label_block_null.IID_NULL, order, 1
    if blocks is not None:
        order = label_block_null.position_block_permutation(
            blocks.identifiers, generator, blocks.order
        )
        yield label_block_null.BLOCK_NULL, order, blocks.size


def run(
    labels: abc.Sequence[int],
    *,
    fit: Fit,
    permutations: int,
    seed: int,
    z_score: float = 3.0,
    blocks: Blocks | None = None,
    quantiles: scores.QuantileControl | None = None,
) -> tuple[Draw, ...]:
    """Refits the whole pipeline on shuffled targets using fixed splits.

    Keep features and splits fixed across refits. Binary and continuous
    outcomes share one permutation so their pairing survives the shuffle.

    Args:
        labels: Original binary outcomes.
        fit: Rebuilds all learned transforms on the permuted labels and
            returns one held-out probability per input row, in order.
        permutations: Number of seeds to check per scheme.
        seed: First seed.
        z_score: Standard errors allowed per draw, before block adjustment.
        blocks: Also shuffle blocks, multiplying the allowance by the
            square root of the configured block size.
        quantiles: Optional paired target and reference prediction callbacks.

    Returns:
        One record per successful fit, ordered by seed then scheme.

    Raises:
        ValueError: Invalid inputs, unscorable labels or predictions.
        LeakageCanaryError: A draw beats any null control.
    """
    if (
        not isinstance(permutations, int)
        or isinstance(permutations, bool)
        or permutations < 1
        or set(labels) != {0, 1}
    ):
        raise ValueError("Require a positive draw count and both classes")
    if not 0 < z_score < math.inf:
        raise ValueError("Invalid standard error allowance")
    if quantiles is not None and len(quantiles.values) != len(labels):
        raise ValueError("Binary and continuous outcomes must align")
    results = []
    for draw_seed in range(seed, seed + permutations):
        for arm, order, size in _orders(len(labels), draw_seed, blocks):
            outcomes = tuple(int(labels[row]) for row in order)
            width = z_score * math.sqrt(size)
            scored = scores.binary_score(outcomes, tuple(fit(outcomes)), width)
            extra = quantiles.score(order, width) if quantiles else None
            result = Draw(draw_seed, arm, scored, extra)
            result.check()
            results.append(result)
    return tuple(results)
