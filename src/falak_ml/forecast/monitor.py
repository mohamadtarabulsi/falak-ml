# SPDX-License-Identifier: SUL-1.0
"""Fit and replay release-aware anomaly monitors directly from a panel."""

from collections import abc
import dataclasses

import pandas as pd

from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation
from falak_ml.forecast import component_detector
from falak_ml.forecast import filtering
from falak_ml.forecast import incidents
from falak_ml.forecast import panel
from falak_ml.forecast import runner
from falak_ml.forecast._monitor_metrics import fit_window_detector
from falak_ml.forecast.anomalies import _cutoff, _Cutoff
from falak_ml.forecast.anomaly import _residuals
from falak_ml.forecast.data import DataSource

__all__ = [
    "AnomalyScorer",
    "AnomalyMonitor",
    "fit_anomaly_monitor",
    "fit_window_detector",
]
_KEYS = ["unique_id", "ds"]


def _masked_filter(filter_fn: abc.Callable) -> abc.Callable:
    """Adapts a filter with missing-value support to the forecast interface."""

    def forecast(history, future, **_kwargs):
        observed = history.pivot(index="ds", columns="unique_id", values="y")
        dates = observed.index.append(pd.Index(future["ds"].unique()))
        masked = observed.reindex(dates)
        result = filter_fn(masked)
        if (
            not isinstance(result, filtering.FilterResult)
            or not isinstance(result.mean, pd.DataFrame)
            or not result.mean.index.equals(dates)
            or not result.mean.columns.equals(observed.columns)
        ):
            raise ValueError("Expected a FilterResult on the original grid")
        indices = dates.get_indexer(future["ds"])
        columns = observed.columns.get_indexer(future["unique_id"])
        return future[_KEYS].assign(
            prediction=result.mean.to_numpy()[indices, columns]
        )

    return forecast


def _snapshot(data: panel.Panel, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Captures calendar and inputs available by the detector's fit cutoff."""
    rows = data.frame
    rows = rows.loc[rows["ds"] < cutoff].reset_index(drop=True)
    rows.loc[rows["available_at"] >= cutoff, ["y", "available_at"]] = None
    if data.known:
        columns = [*data.known, "known_at"]
        rows.loc[rows["known_at"] >= cutoff, columns] = None
    return rows


@dataclasses.dataclass(frozen=True, eq=False)
class _Replay:
    """Forecast recipe and the training information set at each origin."""

    forecast: Forecaster
    freq: str
    known: tuple[str, ...]
    horizon: int
    max_history: int | None

    def backtest(
        self,
        data: panel.Panel,
        start: int,
        stop: int,
        *,
        cached: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Forecasts one lead for each target in the half-open date slice."""
        if start < self.horizon or start >= stop:
            raise ValueError("Insufficient history for the requested windows")
        pieces = [] if cached is None else [cached]
        for target in range(start, stop):
            origin = data.dates[target + 1 - self.horizon]
            scored, predictions = runner.forecast_window(
                data,
                origin,
                {"monitor": self.forecast},
                self.horizon,
                self.max_history,
            )
            rows = scored.assign(prediction=predictions[:, 0], model="monitor")
            pieces.append(rows.loc[rows["horizon"] == self.horizon])
        truth = data.frame[[*_KEYS, "y", "available_at"]].rename(
            columns={"y": "actual"}
        )
        return pd.concat(pieces, ignore_index=True).merge(
            truth, on=_KEYS, validate="one_to_one"
        )


@dataclasses.dataclass(frozen=True, eq=False)
class AnomalyMonitor:
    """Frozen residual detector paired with a rolling forecast recipe."""

    detector: incidents.JointDetector | component_detector.ComponentDetector
    window: int
    _recipe: _Replay = dataclasses.field(repr=False)
    _snapshot: pd.DataFrame = dataclasses.field(repr=False)

    def _later(
        self,
        data: DataSource,
        as_of: _Cutoff | None,
        context: int,
        *,
        cached: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        recipe = self._recipe
        prepared = panel.prepare(data, freq=recipe.freq, known=recipe.known)
        fitted = self.detector.as_of
        if not _snapshot(prepared, fitted).equals(self._snapshot):
            raise ValueError("History changed since fitting. Refit the monitor")
        dates = prepared.dates
        stop = len(dates)
        if as_of is not None:
            cutoff = _cutoff(as_of)
            if cutoff <= fitted:
                raise ValueError("Score as_of must be later than fit as_of")
            stop = int(dates.searchsorted(cutoff))
        first = int(dates.searchsorted(fitted)) + recipe.horizon - 1
        if first >= stop:
            raise ValueError("No post-fit targets for this horizon")
        start = first - context
        if cached is not None:
            start += cached["ds"].nunique()
        return recipe.backtest(prepared, start, stop, cached=cached)

    def residuals(
        self, data: DataSource, *, as_of: _Cutoff | None = None
    ) -> pd.DataFrame:
        """Returns post-fit forecasts with released outcomes by component.

        Args:
            data: Updated panel including the unchanged original history.
            as_of: Optional exclusive cutoff for outcome releases.

        Returns:
            A backtest with one row per released component and date, including
            the signed error actual minus prediction.
        """
        rows = self._later(data, as_of, 0)
        return _released(rows, as_of)

    def score(
        self, data: DataSource, *, as_of: _Cutoff | None = None
    ) -> pd.DataFrame:
        """Scores post-fit origins and abstains on incomplete windows.

        Args:
            data: Updated panel including the unchanged original history.
            as_of: Optional exclusive release cutoff. Omit for retrospective
                analysis after every recorded label has been published.

        Returns:
            One joint decision per target date or one per component when
            requested. Includes anomaly_score, p_value, is_anomaly and the
            last release time of each decision's inputs.
        """
        rows = self._later(data, as_of, self.window - 1)
        return self.detector.score(rows, as_of=as_of)


def _released(rows: pd.DataFrame, as_of: _Cutoff | None) -> pd.DataFrame:
    if as_of is not None:
        rows = rows.loc[rows["available_at"] < _cutoff(as_of)]
    return rows.assign(residual=_residuals(rows))


def fit_anomaly_monitor(
    data: DataSource,
    *,
    as_of: _Cutoff,
    model: Forecaster | None = None,
    filter_fn: (
        abc.Callable[[pd.DataFrame], filtering.FilterResult] | None
    ) = None,
    windows: int = 50,
    calibration: int = 20,
    horizon: int = 1,
    window: int = 1,
    method: str = "mahalanobis",
    alpha: float = 0.05,
    component_wise: bool = False,
    clusters: int | None = None,
    estimator: object | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    max_history: int | None = None,
) -> AnomalyMonitor:
    """Fits a calibrated detector to out-of-sample errors on aligned series.

    Args:
        data: Regular long-form panel or CSV, including release timestamps.
        as_of: Exclusive release cutoff for training and calibration.
        model: Fresh forecast recipe for each origin, as accepted by run.
        filter_fn: Alternative callable taking a wide frame with the forecast
            block masked and returning a FilterResult on that same grid.
        windows: Number of rolling targets immediately before as_of.
        calibration: Number of final complete detector windows held out.
        horizon: Forecast lead to monitor. Origins advance one period at a time.
        window: Number of trailing dates in each score vector.
        method: "mahalanobis", "kmeans", "wasserstein" or "pyod".
        alpha: Upper-tail probability for reporting an incident.
        component_wise: Fit and calibrate residuals separately per series.
            In this mode alpha is a per-series threshold.
        clusters: Number of centers for kmeans.
        estimator: Cloneable outlier estimator for pyod.
        freq: Calendar alias used by prepare.
        known: Released covariates for the forecast recipe.
        max_history: Optional limit on released history supplied at each fit.

    Returns:
        An anomaly monitor with a fixed detector and replayable recipe.
    """
    scorer = AnomalyScorer(
        method=method,
        window=window,
        alpha=alpha,
        component_wise=component_wise,
        clusters=clusters,
        estimator=estimator,
    )
    training = _training(
        data,
        as_of=as_of,
        model=model,
        filter_fn=filter_fn,
        windows=windows,
        horizon=horizon,
        freq=freq,
        known=known,
        max_history=max_history,
    )
    return training.fit(scorer, calibration)


@dataclasses.dataclass(frozen=True, kw_only=True)
class AnomalyScorer:
    """Detector settings for one named view of a rolling forecast.

    Attributes:
        method: One of mahalanobis, kmeans, wasserstein or pyod.
        window: Number of trailing target dates per decision.
        alpha: Upper-tail probability for each alert.
        component_wise: Fit and calibrate each component separately.
        clusters: Number of centers for kmeans.
        estimator: Cloneable outlier estimator for pyod.
        calibration: Optional number of complete windows held out, overriding
            the shared suite setting.
    """

    method: str = "mahalanobis"
    window: int = 1
    alpha: float = 0.05
    component_wise: bool = False
    clusters: int | None = None
    estimator: object | None = None
    calibration: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.component_wise, bool):
            raise ValueError("Expected boolean component_wise")
        _validation.positive(self.window, "window")
        if self.calibration is not None:
            _validation.positive(self.calibration, "calibration")


def _training(
    data, *, as_of, model, filter_fn, windows, horizon, freq, known, max_history
) -> "_Training":
    """Produces a single release-aware forecast table for calibration."""
    if (model is None) == (filter_fn is None) or not callable(
        model if model is not None else filter_fn
    ):
        raise ValueError("Supply exactly one callable model or filter_fn")
    prepared = panel.prepare(data, freq=freq, known=known)
    if filter_fn is not None:
        if prepared.known:
            raise ValueError("Known covariates require a forecast model")
        model = _masked_filter(filter_fn)
    count = _validation.positive(windows, "windows")
    horizon = _validation.positive(horizon, "horizon")
    cutoff = _cutoff(as_of)
    stop = int(prepared.dates.searchsorted(cutoff))
    recipe = _Replay(model, prepared.freq, prepared.known, horizon, max_history)
    rows = recipe.backtest(prepared, stop - count, stop)
    return _Training(recipe, cutoff, rows, _snapshot(prepared, cutoff))


@dataclasses.dataclass(frozen=True, eq=False)
class _Training:
    """Shared forecast rows used only while fitting the detectors."""

    recipe: _Replay
    cutoff: pd.Timestamp
    rows: pd.DataFrame
    snapshot: pd.DataFrame

    def fit(self, scorer: AnomalyScorer, calibration: int) -> AnomalyMonitor:
        """Fits and calibrates one independent detector."""
        options = dict(
            as_of=self.cutoff,
            calibration=(
                calibration
                if scorer.calibration is None
                else scorer.calibration
            ),
            model="monitor",
            horizon=self.recipe.horizon,
            window=int(scorer.window),
            method=scorer.method,
            alpha=scorer.alpha,
        )
        if scorer.component_wise:
            detector = component_detector.fit_component_detector(
                self.rows,
                **options,
                estimator=scorer.estimator,
                clusters=scorer.clusters,
            )
        elif scorer.method in ("wasserstein", "pyod"):
            if scorer.clusters is not None:
                raise ValueError("clusters applies only to kmeans")
            detector = fit_window_detector(
                self.rows, **options, estimator=scorer.estimator
            )
        else:
            if scorer.estimator is not None:
                raise ValueError("estimator applies only to pyod")
            detector = incidents.fit_joint_detector(
                self.rows, **options, clusters=scorer.clusters
            )
        return AnomalyMonitor(
            detector, int(scorer.window), self.recipe, self.snapshot
        )
