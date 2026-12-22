# SPDX-License-Identifier: SUL-1.0
"""Detect individual anomalous streams on a shared observation calendar."""

from collections import abc
import dataclasses

import pandas as pd

from falak_ml.forecast import _incidents
from falak_ml.forecast import _monitor_metrics
from falak_ml.forecast import incidents
from falak_ml.forecast.anomalies import _cutoff, _Cutoff


@dataclasses.dataclass(frozen=True, eq=False)
class ComponentDetector:
    """Separate fitted window detectors for every series and input signal."""

    as_of: pd.Timestamp
    method: str
    alpha: float
    _signals: _incidents.Signals = dataclasses.field(repr=False)
    _members: tuple[tuple[object, str, incidents.JointDetector], ...] = (
        dataclasses.field(repr=False)
    )

    def summary(self) -> pd.DataFrame:
        """Returns the number of training and held-out windows per component."""
        return pd.DataFrame(
            [
                dict(
                    unique_id=series,
                    signal=name,
                    n_history=fit.n_history,
                    n_calibration=fit.n_calibration,
                )
                for series, name, fit in self._members
            ]
        )

    def score(
        self, data: pd.DataFrame, *, as_of: _Cutoff | None = None
    ) -> pd.DataFrame:
        """Scores each component using its own trailing window and calibration.

        Args:
            data: Backtest or standalone signals on the fitted grid. Include
                preceding dates as context for the first post-fit origin.
            as_of: Exclusive release cutoff. By default use all releases.

        Returns:
            One row per scheduled post-fit target, series and signal. A
            missing input suppresses only the affected component's decisions.
            The available_at value is the latest release in its window.
        """
        cutoff = _incidents.score_cutoff(self.as_of, as_of)
        batches = _incidents.components(data, self._signals, cutoff)
        parts = []
        for member, batch in zip(self._members, batches, strict=True):
            series, name, fit = member
            # Reuse joint scoring on one aligned column, including its gaps.
            # pylint: disable-next=protected-access
            rows = fit._score(batch.later(self.as_of))
            parts.append(rows.assign(unique_id=series, signal=name))
        return pd.concat(parts, ignore_index=True).sort_values(
            "ds", kind="stable", ignore_index=True
        )


def fit_component_detector(
    data: pd.DataFrame,
    *,
    as_of: _Cutoff,
    calibration: int,
    model: str | None = None,
    columns: abc.Sequence[str] = (),
    horizon: int = 1,
    window: int = 1,
    method: str = "mahalanobis",
    alpha: float = 0.05,
    clusters: int | None = None,
    estimator: object | None = None,
) -> ComponentDetector:
    """Fits and calibrates one window detector per series and signal.

    Args:
        data: Forecast backtest or a frame with unique_id, ds, available_at
            and signal columns. Timestamps must be timezone-naive UTC.
        as_of: Exclusive cutoff on releases for fitting and calibration.
        calibration: Final complete windows to hold out for each component.
        model: Required for backtest data. Omit for standalone signals.
        columns: Numeric or boolean signals. Defaults to signed residuals for
            forecast data.
        horizon: Single forecast lead to monitor.
        window: Number of trailing scheduled dates per observation.
        method: "mahalanobis", "kmeans", "wasserstein" or "pyod".
        alpha: Per-component upper-tail threshold, without adjustment for
            testing multiple signals.
        clusters: Number of centers for kmeans. Defaults to two.
        estimator: Cloneable estimator for pyod, fitted afresh per component.

    Returns:
        A detector for the series with at least one released record.

    Raises:
        ValueError: Invalid inputs or insufficient released windows for any
            component. The detector never drops a sparse signal silently.
    """
    cutoff = _cutoff(as_of)
    signals = _incidents.design(model, columns, horizon, window)
    members = []
    for batch in _incidents.components(data, signals, cutoff):
        series = batch.signals.series[0]
        name = (batch.signals.columns or ("residual",))[0]
        try:
            fit = _monitor_metrics.fit_batch(
                batch,
                as_of=cutoff,
                calibration=calibration,
                method=method,
                alpha=alpha,
                estimator=estimator,
                clusters=clusters,
            )
        except ValueError as error:
            raise ValueError(
                f"Series {series!r}, signal {name!r}: {error}"
            ) from error
        members.append((series, name, fit))
    ids = tuple(dict.fromkeys(key for key, _, _ in members))
    return ComponentDetector(
        cutoff,
        method,
        float(alpha),
        dataclasses.replace(signals, series=ids),
        tuple(members),
    )
