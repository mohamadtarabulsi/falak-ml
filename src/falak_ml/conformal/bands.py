# SPDX-License-Identifier: SUL-1.0
"""Group-specific probability bands with an explicit caller-owned registry."""

import collections.abc
import dataclasses
import types

from falak_ml.conformal import online_aci
from falak_ml.conformal import venn_abers


@dataclasses.dataclass(frozen=True)
class BandFit:
    """Pooled and group-specific probability calibrators.

    Attributes:
        pooled: Calibrator fitted to the full sample.
        by_bin: Calibrators for sufficiently large groups.
    """

    pooled: venn_abers.VennAbersCalibrator
    by_bin: collections.abc.Mapping[str, venn_abers.VennAbersCalibrator]

    def interval(
        self, score: online_aci.Number, bin_label: str
    ) -> venn_abers.Interval:
        """Computes a probability band, pooling sparse or unseen groups.

        Args:
            score: Score on the calibration scale.
            bin_label: Group known at prediction time.

        Returns:
            Lower, upper and merged probabilities.

        Raises:
            ValueError: Invalid score.
            TypeError: Unsupported score type.
        """
        return self.by_bin.get(bin_label, self.pooled).predict_interval(score)


def fit_band(
    scores: collections.abc.Sequence[online_aci.Number],
    labels: collections.abc.Sequence[int],
    bins: collections.abc.Sequence[str],
    *,
    min_bin_rows: int = 30,
) -> BandFit:
    """Fits binary probability bands from scores and their resolved labels.

    Args:
        scores: Held-out scores.
        labels: Aligned binary outcomes.
        bins: Aligned group identifiers known when scoring.
        min_bin_rows: Minimum sample size for an independent fit.

    Returns:
        Fitted pooled and group-specific calibrators.

    Raises:
        ValueError: Invalid limit, empty data or misaligned or invalid rows.
        TypeError: Unsupported score type.
    """
    if (
        isinstance(min_bin_rows, bool)
        or not isinstance(min_bin_rows, int)
        or min_bin_rows < 1
    ):
        raise ValueError("Expected a positive minimum group size")
    indices: dict[str, list[int]] = {}
    for index, key in enumerate(bins):
        if not isinstance(key, str) or not key:
            raise ValueError("Expected nonempty group names")
        indices.setdefault(key, []).append(index)
    if len(bins) != len(scores):
        raise ValueError("Expected one group per score")
    pooled = venn_abers.VennAbersCalibrator().fit(scores, labels)
    by_bin = {
        key: venn_abers.VennAbersCalibrator().fit(
            [scores[i] for i in rows], [labels[i] for i in rows]
        )
        for key, rows in indices.items()
        if len(rows) >= min_bin_rows
    }
    return BandFit(pooled, types.MappingProxyType(by_bin))


def resolve(
    key: str, *, registry: collections.abc.Mapping[str, BandFit]
) -> BandFit:
    """Resolves a named calibration fit without global state.

    Args:
        key: Identifier for the desired calibration.
        registry: Caller-provided mapping of names to fitted bands.

    Returns:
        The requested fit.

    Raises:
        KeyError: The key is unknown.
        TypeError: The registry entry is not a band fit.
    """
    fit = registry[key]
    if not isinstance(fit, BandFit):
        raise TypeError("Expected a fitted band")
    return fit
