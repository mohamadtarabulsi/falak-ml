# SPDX-License-Identifier: SUL-1.0
"""Self-contained seven-quantile forecasts for downstream consumers.

Supply all seven quantiles from one calibration sample. The snapshot checks
levels and ordering. The caller supplies the source identifier.
"""

import dataclasses
import decimal
import types

from falak_ml.conformal import quantile_levels


@dataclasses.dataclass(frozen=True)
class Distribution:
    """Immutable forecast with a nominal 90% interval and its provenance.

    Attributes:
        quantiles: Copy of the seven calibrated quantiles.
        horizon: Time horizon of the outcome.
        source_hash: Caller-supplied identifier of the calibration source.
        conformal_lower: Fifth percentile.
        conformal_upper: Ninety-fifth percentile.
    """

    quantiles: quantile_levels.Grid
    horizon: str
    source_hash: str
    conformal_lower: decimal.Decimal = dataclasses.field(init=False)
    conformal_upper: decimal.Decimal = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        if not all(
            isinstance(value, str) and value.strip()
            for value in (self.horizon, self.source_hash)
        ):
            raise ValueError("Expected a horizon and calibration identifier")
        snapshot = types.MappingProxyType(dict(self.quantiles))
        lower, upper = quantile_levels.central_band(snapshot)
        object.__setattr__(self, "quantiles", snapshot)
        object.__setattr__(self, "conformal_lower", lower)
        object.__setattr__(self, "conformal_upper", upper)


def grid_to_distribution(
    grid: quantile_levels.Grid, *, horizon: str, source_hash: str
) -> Distribution:
    """Captures a calibrated forecast before subsequent updates.

    Args:
        grid: Finite, nondecreasing quantiles for all seven levels.
        horizon: Prediction horizon.
        source_hash: Identifier of the calibration source.

    Returns:
        A forecast whose central interval is taken from the supplied grid.

    Raises:
        ValueError: Invalid grid, missing horizon or missing identifier.
    """
    return Distribution(grid, horizon, source_hash)
