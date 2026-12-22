# SPDX-License-Identifier: SUL-1.0
"""Fit reusable Polars forecasts with a disjoint calibration tail."""

from __future__ import annotations
import os

from collections import abc
import dataclasses
from typing import Any, Self, TYPE_CHECKING

from falak_ml.forecast import objects, polars_horizon, polars_partial
from falak_ml.forecast import polars_design, polars_group, polars_options
from falak_ml.forecast import _polars_recalibrate, _polars_transfer
from falak_ml.forecast import _polars_starts
from falak_ml.forecast import _validation, polars_input, polars_scores
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.polars_cv import rolling_predictions
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast.polars_fitted import PolarsFitted


_KEYS = ["model", "unique_id", "horizon"]
# The wrapper retains the deployment cutoff across incremental updates.
# pylint: disable=protected-access


def calibrate_polars(
    data: polars_input.Source,
    models: polars_options.Models | None = None,
    *,
    horizon: int | abc.Sequence[int],
    windows: int,
    step: int | None = None,
    refit: bool | int = True,
    level: float = 0.9,
    asymmetric: bool = False,
    calibration_window: int | None = None,
    max_history: int | None = None,
    keep_last_n: int | None = None,
    freq: str | int = "D",
    known: abc.Sequence[str] = (),
    date_features: abc.Sequence[str] = (),
    date_encoding: str = "raw",
    date_timezone: str = "UTC",
    known_by_horizon: abc.Mapping[int, abc.Sequence[str]] | None = None,
    past: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    strategy: str = "direct",
    lags: abc.Sequence[int] = (1, 7),
    lag_transforms: lt.Requests | None = None,
    group_lag_transforms: polars_group.Requests | None = None,
    groupby: abc.Sequence[str] = (),
    time_agg: str | None = "sum",
    expanding: bool = False,
    ewm: float | None = None,
    rolling: abc.Sequence[int] = (),
    seasonal: abc.Sequence[tuple[int, int]] = (),
    statistics: abc.Sequence[str] | None = None,
    quantiles: abc.Sequence[float] | None = None,
    offset: int = 1,
    differences: int | abc.Sequence[int] | str = (),
    log1p: bool = False,
    scale: str | bool = False,
    boxcox: bool = False,
    season_length: int | None = None,
    global_transformer: Any = None,
    target_transforms: abc.Sequence[Any] | None = None,
    freeze_scale: bool = False,
    sample_weight: str | None = None,
    fit_kwargs: polars_options.FitOptions | None = None,
) -> CalibratedPolars:
    """Fit a forecast and retain released errors from disjoint end windows.

    Pass model and feature options as in fit_polars. Each window starts at
    least the maximum lead after its predecessor. With refit=False, train
    once before the first window and preserve those parameters at deployment.
    True or a positive cadence enables rolling refits plus a final fit on
    all released labels. calibration_window caps releases per ID, lead and
    estimator. Missing support yields null bounds alongside point forecasts.
    Set asymmetric=True to retain signed errors for equal-tail intervals.
    """
    if level is None:
        raise ValueError("A calibration level is required")
    polars_scores.validate(level, calibration_window, asymmetric)
    design = polars_design.prepare(
        data,
        models,
        horizon,
        freq,
        known,
        past,
        static,
        strategy,
        lags,
        lag_transforms,
        group_lag_transforms,
        groupby,
        time_agg,
        expanding,
        ewm,
        rolling,
        seasonal,
        statistics,
        quantiles,
        offset,
        max_history,
        differences,
        log1p,
        scale,
        boxcox=boxcox,
        season_length=season_length,
        global_transformer=global_transformer,
        target_transforms=target_transforms,
        freeze_scale=freeze_scale,
        date_features=date_features,
        date_encoding=date_encoding,
        date_timezone=date_timezone,
        known_by_horizon=known_by_horizon,
        sample_weight=sample_weight,
        fit_kwargs=fit_kwargs,
    )
    if (
        step is not None
        and _validation.positive(step, "step") < design.plan.horizon
    ):
        raise ValueError("step must be at least the maximum calibration lead")
    backtest, last = rolling_predictions(
        design, windows, step, refit, None, None
    )
    count = design.panel.count
    if refit is False:
        late = _polars_starts.late(design.panel)
        final = dataclasses.replace(
            design.at(count, last, partial=bool(late)),
            _keep_last_n=keep_last_n,
        )
        _polars_starts.announce(late, final)
    else:
        final = _polars_starts.deploy(design, keep_last_n=keep_last_n)
    return _calibrated(
        backtest, final, windows, step, level, calibration_window, asymmetric
    )


def from_holdout(
    backtest: pl.DataFrame | None,
    final: PolarsFitted,
    step: int | None,
    level: float,
    calibration_window: int | None,
    asymmetric: bool,
) -> CalibratedPolars:
    """Reuse disjoint winner forecasts, counting back from the latest origin."""
    if backtest is None:
        raise ValueError("Reserve holdout windows when tuning to calibrate")
    if level is None:
        raise ValueError("A calibration level is required")
    polars_scores.validate(level, calibration_window, asymmetric)
    width = final._plan.horizon
    stride = width if step is None else int(step)
    every = (width + stride - 1) // stride
    origins = (
        backtest.select("origin")
        .unique()
        .sort("origin", descending=True)
        .gather_every(every)
    )
    return _calibrated(
        backtest.join(origins, on="origin", how="semi"),
        final,
        origins.height,
        stride * every,
        level,
        calibration_window,
        asymmetric,
    )


def _calibrated(
    backtest: pl.DataFrame,
    final: PolarsFitted,
    windows: int,
    step: int | None,
    level: float,
    calibration_window: int | None,
    asymmetric: bool,
) -> CalibratedPolars:
    """Keep only released scores, optionally capped by publication order."""
    if calibration_window is not None:
        calibration_window = int(calibration_window)
    errors = released_errors(backtest, calibration_window, asymmetric)
    return CalibratedPolars(
        polars_partial.IncrementalPolars(final),
        errors,
        final._state.instant,
        int(windows),
        final._plan.horizon if step is None else int(step),
        float(str(level)),
        calibration_window,
    )


def released_errors(
    backtest: pl.DataFrame,
    calibration_window: int | None,
    asymmetric: bool,
) -> pl.DataFrame:
    """Keep the most recently released residuals per model, series and lead."""
    engine = _library("polars")
    errors = (
        backtest.filter(engine.col("y").is_not_null())
        .select(
            *_KEYS,
            "origin",
            "ds",
            "available_at",
            signed_error=engine.col("y") - engine.col("prediction"),
        )
        .with_columns(
            absolute_error=engine.col("signed_error").abs(),
        )
        .sort("available_at", "origin", *_KEYS)
    )
    if asymmetric:
        errors = errors.select(
            *_KEYS,
            "origin",
            "ds",
            "available_at",
            "absolute_error",
            "signed_error",
        )
    else:
        errors = errors.drop("signed_error")
    if not errors["absolute_error"].is_finite().all():
        raise ValueError("Calibration errors exceed float64 range")
    if calibration_window is not None:
        errors = errors.filter(
            engine.int_range(engine.len(), 0, -1).over(_KEYS)
            <= min(calibration_window, errors.height)
        )
    return errors


@dataclasses.dataclass(frozen=True, eq=False)
class CalibratedPolars:
    """Point forecasts with fixed, release-checked calibration evidence."""

    _model: polars_partial.IncrementalPolars
    _errors: pl.DataFrame
    _cutoff: int
    windows: int
    step: int
    level: float
    calibration_window: int | None

    @property
    def errors(self) -> pl.DataFrame:
        """Return retained absolute and, when configured, signed errors."""
        return self._errors.clone()

    @property
    def asymmetric(self) -> bool:
        """Whether signed errors determine the two tails independently."""
        return "signed_error" in self._errors.columns

    def recalibrate(
        self,
        new_data: polars_input.Source,
        *,
        windows: int | None = None,
        step: int | None = None,
    ) -> CalibratedPolars:
        """Advance a copy, replacing interval errors without refitting.

        Supply every series from its current origin through a common end.
        """
        evidence = _polars_recalibrate.replay(
            self._model,
            new_data,
            self.windows if windows is None else windows,
            self.step if step is None else step,
        )
        return _calibrated(
            *evidence, self.level, self.calibration_window, self.asymmetric
        )

    def transfer(
        self,
        history: polars_input.Source,
        *,
        windows: int | None = None,
        step: int | None = None,
        asymmetric: bool = True,
    ) -> CalibratedPolars:
        """Reuse fitted models with calibration errors from new series only.

        Supply complete histories for previously unseen IDs, including
        known covariates with release timestamps. The first calibration
        origin must be on or after source calibration. At least two disjoint
        windows are required. The saved schedule is used unless overridden.
        Asymmetric intervals use separate signed tails by default.
        """
        if not isinstance(asymmetric, bool):
            raise ValueError("asymmetric must be a boolean")
        windows = (
            self.windows
            if windows is None
            else _validation.positive(windows, "windows")
        )
        step = self.step if step is None else _validation.positive(step, "step")
        backtest, final = _polars_transfer.recalibrate(
            self._model._states[0], history, self._cutoff, windows, step
        )
        return _calibrated(
            backtest,
            final,
            windows,
            step,
            self.level,
            self.calibration_window,
            asymmetric,
        )

    @property
    def origins(self) -> pl.DataFrame:
        """Return the next issuance timestamp per ID."""
        return self._model.origins

    def make_future_dataframe(
        self,
        *,
        ids: abc.Sequence[str | int] | pl.Series | None = None,
        horizon: polars_horizon.Horizon = None,
    ) -> pl.DataFrame:
        """Return the required future plan keys at each selected origin."""
        return self._model.make_future_dataframe(ids=ids, horizon=horizon)

    def get_missing_future(
        self,
        future: polars_input.Source,
        *,
        ids: abc.Sequence[str | int] | pl.Series | None = None,
        horizon: polars_horizon.Horizon = None,
    ) -> pl.DataFrame:
        """Report missing keys for the selected series and forecast leads."""
        return self._model.get_missing_future(future, ids=ids, horizon=horizon)

    def update(self, new_data: polars_input.Source) -> CalibratedPolars:
        """Advance selected histories without revising calibration evidence."""
        self._model.update(new_data)
        return self

    def predict(
        self,
        future: polars_input.Source | None = None,
        *,
        ids: abc.Sequence[str | int] | pl.Series | None = None,
        horizon: polars_horizon.Horizon = None,
        level: float | None = None,
        levels: abc.Sequence[float] | None = None,
    ) -> pl.DataFrame:
        """Predict points, interval limits and calibration sample counts.

        Use level to override the saved coverage target for this call only.
        Pass levels instead to issue one row per target in the requested
        order, using a single prediction pass.
        Recursive leads beyond calibration support retain point forecasts
        with zero calibration rows and null lower and upper limits.
        """
        if level is None and levels is None:
            level = self.level
        coverage = polars_scores.validate(level, None, levels=levels)
        assert coverage is not None
        predictions = self._model.predict(future, ids=ids, horizon=horizon)
        return _polars_transfer.intervals(predictions, self._errors, coverage)

    @objects.writes
    def save(
        self, path: str | os.PathLike[str], *, data_only: bool = False
    ) -> None:
        """Write a validated numeric archive including calibration errors."""
        with objects.fallback(self, path, data_only):
            # pylint: disable-next=import-outside-toplevel
            from falak_ml.forecast import polars_calibration_io

            polars_calibration_io.save(self, path)

    @classmethod
    @objects.reads
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        trusted: bool = False,
        sha256: str | None = None,
    ) -> Self:
        """Restore numeric parameters, histories and calibration evidence."""
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        # pylint: disable-next=import-outside-toplevel
        from falak_ml.forecast import polars_calibration_io

        return polars_calibration_io.load(path)
