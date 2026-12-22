# SPDX-License-Identifier: SUL-1.0
"""Inspect an explicit forecasting configuration before scheduling a fit."""

import dataclasses
from typing import Any

from falak_ml.forecast import _capability_rules as rules
from falak_ml.forecast import _local_minimum
from falak_ml.forecast import _validation


@dataclasses.dataclass(frozen=True)
class ModelCapabilities:
    """Describes one point recipe and optional related forecasting workflows.

    Feature flags describe inputs consumed by the recipe through a compatible
    entry point. A false flag also covers inputs silently ignored by a model.
    Companion names identify separate Python functions. The point recipe
    itself always returns point predictions.

    Attributes:
        name: Catalog name or supported standalone factory.
        family: Forecasting method family.
        extra: Installation extra including the forecast dependencies.
        packages: Additional packages to install separately.
        predictor: Can serve as an explicit Predictor candidate.
        persistence: Can be saved as a Predictor member.
        refit: Model is estimated again for each prediction even in Predictor.
        known: Uses known numeric inputs for future dates.
        requires_known: At least one such feature must be supplied.
        past: Supports released historical features.
        static: Supports static features.
        categorical: Supports categorical inputs in its mixed feature API.
        sample_weight: Supports sample weights in its training API.
        known_by_horizon: Supports distinct known columns per lead.
        joint: Treats aligned series as dependent targets in this recipe.
        min_series: Lower bound on the number of aligned target series.
        max_series: Upper bound for a fixed-dimensional system.
        lookback: Explicit lag or context width, where applicable.
        strategy: The configured forecast strategy, where applicable.
        samples: Native sample function, if available.
        quantiles: Native quantile function, if available.
        finetune: Related fine-tuning function, if available.
        restricted: Requires explicit license acknowledgement before use.
        notes: Additional model-specific constraints.
        local_checkpoint: Factory for a portable binding to local weights.
        published_checkpoint: Factory that names published weights by their ID.
        max_horizon: Upper bound on forecast length, when known.
    """

    name: str
    family: str
    extra: str = "forecast"
    packages: tuple[str, ...] = ()
    predictor: bool = False
    persistence: bool = False
    refit: bool = False
    known: bool = False
    requires_known: bool = False
    past: bool = False
    static: bool = False
    categorical: bool = False
    sample_weight: bool = False
    known_by_horizon: bool = False
    joint: bool = False
    min_series: int = 1
    max_series: int | None = None
    lookback: int | None = None
    strategy: str | None = None
    samples: str | None = None
    quantiles: str | None = None
    finetune: str | None = None
    restricted: bool = False
    notes: tuple[str, ...] = ()
    local_checkpoint: str | None = None
    published_checkpoint: str | None = None
    max_horizon: int | None = None
    _minimum: int | _local_minimum.Requirement | None = dataclasses.field(
        default=None, repr=False
    )
    _add_leads: bool = dataclasses.field(default=False, repr=False)

    def minimum_history(
        self, horizon: int = 1, *, bridge: int = 0
    ) -> int | None:
        """Returns a structural lower bound in released rows per series.

        Args:
            horizon: Positive number of forecast steps through the last lead.
            bridge: Additional steps between the last release and first lead.

        Returns:
            Rows required by window construction, or None when unknown. An
            estimator, feature transform or particular dataset may need more.
        """
        steps = _validation.positive(horizon, "horizon")
        if (
            isinstance(bridge, bool)
            or not isinstance(bridge, int)
            or bridge < 0
        ):
            raise ValueError("bridge must be a nonnegative integer")
        if isinstance(self._minimum, _local_minimum.Requirement):
            return self._minimum.rows(steps, bridge)
        if self._minimum is None:
            return None
        return self._minimum + (steps + bridge if self._add_leads else 0)

    def validate(
        self,
        *,
        history: int | None = None,
        horizon: int = 1,
        bridge: int = 0,
        n_series: int | None = None,
        known: bool | None = None,
        past: bool = False,
        static: bool = False,
        categorical: bool = False,
        sample_weight: bool = False,
        known_by_horizon: bool = False,
        joint: bool = False,
        predictor: bool = False,
        persistence: bool = False,
        samples: bool = False,
        quantiles: bool = False,
    ) -> None:
        """Checks requested capabilities without fitting or loading weights.

        Pass the shortest available history at the first cutoff and the
        largest lead. Omit unknown counts or feature availability. Set known
        to False to explicitly check a design without known inputs. True
        flags require the corresponding capability on this recipe.

        Raises:
            ValueError: Invalid counts, unsupported features or too few rows.
        """
        minimum = self.minimum_history(horizon, bridge=bridge)
        if self.max_horizon is not None and horizon + bridge > self.max_horizon:
            raise ValueError(
                f"{self.name} supports at most {self.max_horizon} steps"
            )
        if history is not None:
            count = _validation.positive(history, "history")
            if minimum is not None and count < minimum:
                raise ValueError(
                    f"{self.name} needs at least {minimum} released rows"
                )
        if n_series is not None:
            if _validation.positive(n_series, "n_series") < self.min_series:
                raise ValueError(
                    f"{self.name} needs at least {self.min_series} series"
                )
            if self.max_series is not None and n_series > self.max_series:
                raise ValueError(
                    f"{self.name} accepts at most {self.max_series} series"
                )
        requested = {
            "past": past,
            "static": static,
            "categorical": categorical,
            "sample_weight": sample_weight,
            "known_by_horizon": known_by_horizon,
            "joint": joint,
            "predictor": predictor,
            "persistence": persistence,
            "samples": samples,
            "quantiles": quantiles,
        }
        if known is not None:
            requested["known"] = known
        for field, flag in requested.items():
            if not isinstance(flag, bool):
                raise ValueError(f"{field} must be a boolean")
            if flag and not getattr(self, field):
                raise ValueError(f"{self.name} does not support {field}")
        if known is False and (self.requires_known or known_by_horizon):
            raise ValueError(f"{self.name} configuration requires known inputs")
        if past and self.strategy == "recursive" and horizon + bridge > 1:
            raise ValueError(
                "Use direct or stacked for multiple leads with past inputs"
            )


def model_capabilities(name: str, **model_options: Any) -> ModelCapabilities:
    """Describes a named forecast recipe without fitting it.

    Args:
        name: A forecast recipe listed by model_names().
        **model_options: The same settings passed to the named factory.
            Restricted recipes can be inspected with their default settings
            without accepting a license.

    Returns:
        A frozen record for the configured recipe and its companions.

    Raises:
        ValueError: Unknown model or incompatible factory settings.
        TypeError: Unrecognized option or incorrect option type.
    """
    return ModelCapabilities(name, **rules.describe(name, model_options))
