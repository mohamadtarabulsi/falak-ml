# SPDX-License-Identifier: SUL-1.0
"""Binary split conformal prediction sets with Venn–Abers probability bands.

Only the prediction set is scored for coverage. Its nominal finite-sample
guarantee assumes a fixed level and exchangeable scores. Online feedback
changes the level, and the probability band is a separate calibration output.
"""

import collections.abc
import dataclasses
import decimal
import math
import typing

from falak_ml.conformal import online_aci
from falak_ml.conformal import venn_abers


@dataclasses.dataclass(frozen=True)
class PredictionInterval:
    """Binary prediction set and class-one probability estimates.

    Attributes:
        point_estimate: Raw probability.
        lower: Venn–Abers probability with a hypothetical negative label.
        upper: Venn–Abers probability with a hypothetical positive label.
        predicted_set: Classes passing the conformal threshold, possibly empty.
        target_coverage: Nominal coverage.
        effective_alpha: Miscoverage level used for this forecast.
    """

    point_estimate: decimal.Decimal
    lower: decimal.Decimal
    upper: decimal.Decimal
    predicted_set: frozenset[int]
    target_coverage: decimal.Decimal
    effective_alpha: decimal.Decimal

    def contains(self, outcome: int) -> bool:
        """Tests membership of the observed label in the prediction set.

        Args:
            outcome: Binary observation.

        Returns:
            Whether this prediction set covered the observation.

        Raises:
            ValueError: Invalid label.
        """
        return venn_abers.binary_label(outcome) in self.predicted_set


def _probability(value: online_aci.Number) -> decimal.Decimal:
    probability = online_aci.as_decimal(value)
    if not 0 <= probability <= 1:
        raise ValueError("Expected probability in [0, 1]")
    return probability


@dataclasses.dataclass
class ConformalPipeline:
    """Calibrates class probabilities and scores from a fixed binary model.

    Attributes:
        controller: Per-model feedback controller with the desired coverage.
    """

    controller: online_aci.OnlineACI = dataclasses.field(
        default_factory=online_aci.OnlineACI
    )
    _scores: tuple[decimal.Decimal, ...] = dataclasses.field(
        init=False, default=(), repr=False
    )
    _band: venn_abers.VennAbersCalibrator = dataclasses.field(
        init=False, default_factory=venn_abers.VennAbersCalibrator
    )

    def fit(
        self,
        probabilities: collections.abc.Sequence[online_aci.Number],
        labels: collections.abc.Sequence[int],
    ) -> typing.Self:
        """Calibrates both methods and resets online feedback.

        Args:
            probabilities: Held-out class-one probabilities.
            labels: Corresponding binary observations.

        Returns:
            This fitted pipeline.

        Raises:
            ValueError: Empty or unaligned sample or invalid data.
            TypeError: Unsupported probability type.
        """
        values = [_probability(value) for value in probabilities]
        self._band.fit(values, labels)
        # Nonconformity is one minus the probability of the observed class.
        self._scores = tuple(
            sorted(
                1 - value if label else value
                for value, label in zip(values, labels, strict=True)
            )
        )
        self.controller.reset()
        return self

    def predict(
        self, probabilities: collections.abc.Sequence[online_aci.Number]
    ) -> list[PredictionInterval]:
        """Predicts all rows at the current conformal level.

        Args:
            probabilities: Class-one probabilities from the same model.

        Returns:
            Sets and bands in input order. If there are too few scores for
            the requested rank, the set contains both classes.

        Raises:
            RuntimeError: Calibration is missing.
            ValueError: Invalid probability.
            TypeError: Unsupported probability type.
        """
        if not self._scores:
            raise RuntimeError("Fit the pipeline first")
        alpha = self.controller.aci_alpha
        size = len(self._scores)
        rank = math.ceil((size + 1) * (1 - alpha))
        # The extra rank represents the future row. Its score is at most 1.
        threshold = (
            self._scores[rank - 1] if rank <= size else decimal.Decimal(1)
        )
        result = []
        for raw in probabilities:
            value = _probability(raw)
            lower, upper, _ = self._band.predict_interval(value)
            classes = frozenset(
                label
                for label, score in enumerate((value, 1 - value))
                if score <= threshold
            )
            result.append(
                PredictionInterval(
                    value,
                    lower,
                    upper,
                    classes,
                    self.controller.target_coverage,
                    alpha,
                )
            )
        return result

    def update(
        self, observed_outcome: int, interval: PredictionInterval
    ) -> decimal.Decimal:
        """Updates the next miscoverage level from one resolved prediction.

        Args:
            observed_outcome: Observed class.
            interval: Forecast issued before observation.

        Returns:
            New miscoverage level.

        Raises:
            ValueError: Invalid outcome.
        """
        return self.controller.update(int(interval.contains(observed_outcome)))

    def update_batch(
        self,
        outcomes: collections.abc.Sequence[int],
        intervals: collections.abc.Sequence[PredictionInterval],
    ) -> decimal.Decimal:
        """Makes one feedback update using a batch's empirical coverage.

        Args:
            outcomes: Observed classes.
            intervals: Corresponding forecasts.

        Returns:
            New miscoverage level.

        Raises:
            ValueError: Invalid, empty or unaligned observations.
        """
        if len(outcomes) < 1:
            raise ValueError("Expected a nonempty batch")
        covered = sum(
            interval.contains(value)
            for value, interval in zip(outcomes, intervals, strict=True)
        )
        return self.controller.update(decimal.Decimal(covered) / len(outcomes))
