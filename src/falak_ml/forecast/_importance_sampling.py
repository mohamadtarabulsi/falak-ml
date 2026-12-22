# SPDX-License-Identifier: SUL-1.0
"""Draws complete series and summarizes repeated paired loss differences."""

import dataclasses
import math
import numbers

import numpy as np
from scipy import stats

from falak_ml.forecast import _validation


@dataclasses.dataclass(frozen=True)
class Options:
    """Controls how many shuffles to attempt and how to report their effects."""

    method: str
    repeats: int
    seed: int
    time_limit: float | None
    subsample_size: int | None
    relative: bool
    confidence_level: float

    def __post_init__(self):
        if self.method not in ("permutation", "replacement"):
            raise ValueError("Expected method 'permutation' or 'replacement'")
        if (
            not isinstance(self.seed, (int, np.integer))
            or isinstance(self.seed, (bool, np.timedelta64))
            or self.seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer")
        _validation.positive(self.repeats, "repeats")
        if self.subsample_size is not None:
            _validation.positive(self.subsample_size, "subsample_size")
        if not isinstance(self.relative, bool):
            raise ValueError("relative must be a boolean")
        level = self.confidence_level
        if (
            not isinstance(level, numbers.Real)
            or isinstance(level, np.timedelta64)
            or not 0 < level < 1
            or not 0 < float(level) < 1
        ):
            raise ValueError("confidence_level must be between zero and one")

    @property
    def rounds(self) -> int:
        """Returns the planned number of draws for each input."""
        return 1 if self.method == "replacement" else int(self.repeats)

    def sample(self, ids: np.ndarray) -> list[str] | None:
        """Uses a separate random stream to avoid conditioning the shuffles."""
        if self.subsample_size is None or self.subsample_size >= len(ids):
            return None
        child = np.random.SeedSequence(self.seed).spawn(1)[0]
        rng = np.random.default_rng(child)
        return sorted(rng.choice(ids, self.subsample_size, replace=False))

    def summarize(self, baseline: float, losses: list[float]) -> dict:
        """Computes Monte Carlo uncertainty conditional on the chosen panel."""
        count = len(losses)
        values = np.asarray(losses, dtype=float)
        level = float(self.confidence_level)
        # Scaling avoids overflow on large but representable forecast errors.
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            try:
                peak = values.max() or 1.0
                perturbed = (values / peak).mean() * peak
                changes = values - baseline
                if self.relative:
                    changes /= baseline
                scale = np.abs(changes).max() or 1.0
                scaled = changes / scale
                mean = scaled.mean() * scale
                spread = scaled.std() * scale
                error = low = high = math.nan
                if count > 1:
                    # stddev uses ddof=0 for compatibility. The standard
                    # error uses the sample variance, with ddof=1.
                    error = spread / math.sqrt(count - 1)
                    critical = stats.t.isf((1 - level) / 2, count - 1)
                    half = critical * error
                    low, high = mean - half, mean + half
            except FloatingPointError as exc:
                raise ValueError("Importance exceeds numeric range") from exc
        return {
            "baseline": baseline,
            "perturbed": perturbed,
            "importance": mean,
            "relative": self.relative,
            "stddev": spread,
            "standard_error": error,
            "confidence_level": level,
            "ci_lower": low,
            "ci_upper": high,
            "repeats": count,
            "stopped_early": count < self.rounds,
        }
