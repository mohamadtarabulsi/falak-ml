# SPDX-License-Identifier: SUL-1.0
"""Fitted local and global transformation pipelines for panel forecasts."""

from collections import abc
import dataclasses
import os
from pathlib import Path

import pandas as pd

from falak_ml.forecast import _pipeline_archive
from falak_ml.forecast import _shared
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import fitted
from falak_ml.forecast import objects
from falak_ml.forecast import panel
from falak_ml.forecast._pipeline_ops import PanelStep, Stage
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.panel import _calendar, _timestamps
from falak_ml.forecast.regression import _Regression


def _copy(frame: pd.DataFrame) -> pd.DataFrame:
    if (
        not isinstance(frame, pd.DataFrame)
        or frame.empty
        or not frame.columns.is_unique
        or frame.columns.nlevels != 1
    ):
        raise ValueError("Expected a nonempty DataFrame with distinct columns")
    return frame.copy()


def published_history(data: panel.Panel, origin: pd.Timestamp) -> pd.DataFrame:
    """Selects the common released prefix without requiring future rows."""
    if origin != data.next_date and origin not in data.dates:
        raise ValueError("origin must be an observed date or next_date")
    rows = data.frame
    late = rows.loc[rows["available_at"] >= origin, "ds"]
    stop = origin if late.empty else late.min()
    history = rows.loc[rows["ds"] < stop].reset_index(drop=True)
    if history.empty:
        raise ValueError("No common published history before origin")
    if data.known and (history["known_at"] >= origin).any():
        raise ValueError("known_at must be strictly before origin")
    frame = history[["unique_id", "ds", "y", *data.known]]
    frame.attrs["forecast_releases"] = _shared.Shared(history["available_at"])
    if data.known:
        frame.attrs["forecast_known_at"] = _shared.Shared(history["known_at"])
    return frame


def _future(stages: tuple[Stage, ...], future: pd.DataFrame) -> pd.DataFrame:
    """Transforms an already checked future grid in its original order."""
    frame = _copy(future)
    if "y" in frame:
        raise ValueError("Future data must exclude y")
    for stage in stages:
        if "y" not in stage.step.columns:
            stage.apply(frame)
    return frame


@dataclasses.dataclass(frozen=True, eq=False)
class FittedPipeline:
    """Fitted transforms for a single training window.

    Attributes:
        origin: First scored period when fitting standalone.
        training: Copy of the transformed history before archival.
    """

    origin: pd.Timestamp
    _stages: tuple[Stage, ...] = dataclasses.field(repr=False)
    _history: pd.DataFrame | None = dataclasses.field(repr=False)
    _freq: str = dataclasses.field(default="D", repr=False)
    _model: fitted.FittedRegression | None = dataclasses.field(
        default=None, repr=False
    )

    @property
    def training(self) -> pd.DataFrame:
        """Returns the transformed history with publication metadata."""
        if self._history is None:
            raise ValueError("Saved pipelines omit the training panel")
        return self._history.copy()

    def fit_regression(
        self,
        model: _Regression | None = None,
        *,
        horizon: int | abc.Sequence[int] = 1,
    ) -> "FittedPipeline":
        """Returns a new pipeline with a regressor fitted on transformed rows.

        Args:
            model: A regression or lag_regression recipe, defaulting to
                scaled ridge. Define any target transforms in the pipeline.
            horizon: Number of leads, or selected direct or stacked leads.

        Returns:
            Independent prediction state at this origin. Labels must be
            released through the immediately preceding observation.
        """
        if model is not None and not isinstance(model, _Regression):
            raise TypeError("Expected a regression or lag_regression recipe")
        data = self.training
        if _calendar(data.ds.max(), 2, self._freq)[-1] != self.origin:
            raise ValueError(
                "Expected observations through the period before origin. "
                "Use pipeline.wrap for delayed labels."
            )
        known = tuple(data.columns[3:])
        data["available_at"] = data.attrs["forecast_releases"]
        if known:
            data["known_at"] = data.attrs["forecast_known_at"]
        predictor = fitted.fit_regression(
            data, model, freq=self._freq, horizon=horizon, known=known
        )
        return dataclasses.replace(self, _model=predictor)

    def _predictor(self) -> fitted.FittedRegression:
        if self._model is None:
            raise ValueError("Call fit_regression before prediction or saving")
        return self._model

    def predict(
        self,
        horizon: int | None = None,
        *,
        future: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Forecasts in original target units from unscaled future features.

        Supply all transformed covariates in their original units, with
        known_at strictly before the origin. Omit horizon for the fit length.
        """
        model = self._predictor()
        inputs = None
        if future is not None:
            inputs = self.transform_future(future)
            if "known_at" in future:
                inputs["known_at"] = future["known_at"]
        result = model.predict(horizon, future=inputs)
        for stage in reversed(self._stages):
            if "y" in stage.step.columns:
                for column in ("prediction", "reference"):
                    stage.apply(result, inverse=True, prediction=column)
        return result

    @objects.writes
    def save(
        self, path: str | os.PathLike[str], *, data_only: bool = False
    ) -> None:
        """Saves supported stages and a fitted regressor to one data file."""
        with objects.fallback(self, path, data_only):
            _pipeline_archive.save(self._stages, self._predictor(), Path(path))

    @classmethod
    @objects.reads
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        trusted: bool = False,
        sha256: str | None = None,
    ) -> "FittedPipeline":
        """Restores inference parameters without the training panel."""
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        stages, model = _pipeline_archive.load(Path(path))
        freq = model._schema.freq  # pylint: disable=protected-access
        return cls(model.origin, stages, None, freq, model)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Transforms all configured columns without refitting or filtering."""
        result = _copy(frame)
        for stage in self._stages:
            stage.apply(result)
        return result

    def transform_future(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Transforms future features known strictly before the fit origin.

        Supply a frame without y. For covariate steps, known_at is required
        for every row and is removed from the returned model inputs.
        """
        data = _copy(frame)
        if any("y" not in stage.step.columns for stage in self._stages):
            if "known_at" not in data:
                raise ValueError("Expected known_at for future covariates")
            if (_timestamps(data.pop("known_at")) >= self.origin).any():
                raise ValueError("known_at must be strictly before origin")
        return _future(self._stages, data)

    def inverse_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Restores all configured columns, requiring invertible steps."""
        result = _copy(frame)
        for stage in reversed(self._stages):
            stage.apply(result, inverse=True)
        return result

    def inverse_predictions(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Restores the prediction column, preserving quantile or sample IDs."""
        return _restore(self._stages, frame)


def _restore(stages: tuple[Stage, ...], frame: pd.DataFrame) -> pd.DataFrame:
    result = _copy(frame)
    if "prediction" not in result:
        raise ValueError("Expected a prediction column")
    for stage in reversed(stages):
        if "y" in stage.step.columns:
            stage.apply(result, inverse=True, prediction="prediction")
    return result


def _fit(
    steps: tuple[PanelStep, ...], history: pd.DataFrame
) -> tuple[tuple[Stage, ...], pd.DataFrame]:
    training = _copy(history)
    stages = tuple(Stage(step) for step in steps)
    for stage in stages:
        stage.apply(training, fit=True)
    return stages, training


@dataclasses.dataclass(frozen=True, eq=False)
class _Wrapped:
    """Stores a reusable pipeline recipe and a forecast callable."""

    steps: tuple[PanelStep, ...]
    model: Forecaster

    def __call__(self, history, future, *, freq):
        """Fits exclusively on the released training slice from the runner."""
        stages, training = _fit(self.steps, history)
        transformed = _future(stages, future)
        result = self.model(training, transformed, freq=freq)
        return _restore(stages, result)


class PanelPipeline:
    """Composes transformations in order and inverts them in reverse order.

    Example:
        pipe = PanelPipeline(
            PanelStep("boxcox"),
            PanelStep("standard", global_fit=True),
        )
        models = {"scaled": pipe.wrap(forecaster)}
    """

    def __init__(self, *steps: PanelStep):
        if not steps or not all(isinstance(step, PanelStep) for step in steps):
            raise ValueError("Expected one or more PanelStep objects")
        self.steps = steps

    def fit(
        self,
        data: DataSource,
        *,
        origin: str | pd.Timestamp | None = None,
        freq: str = "D",
    ) -> FittedPipeline:
        """Fits a fresh pipeline on a common published training prefix.

        Args:
            data: A regular panel accepted by forecast.prepare. Provide
                known_at when transforming numeric future covariates.
            origin: First scored timestamp, defaulting to the first period
                after the last observed label. Only earlier publications
                contribute to fitted parameters.
            freq: Pandas frequency shared by all series.

        Returns:
            Independent fitted steps and a transformed training panel.
        """
        known = tuple(
            dict.fromkeys(
                name
                for step in self.steps
                for name in step.columns
                if name != "y"
            )
        )
        prepared = panel.prepare(data, freq=freq, known=known)
        cutoff = (
            prepared.next_date
            if origin is None
            else _timestamps(pd.Series([origin], name="origin")).iat[0]
        )
        history = published_history(prepared, cutoff)
        return FittedPipeline(cutoff, *_fit(self.steps, history), freq)

    def wrap(self, model: Forecaster) -> Forecaster:
        """Fits anew per forecast call and returns predictions in input units.

        Use with the forecast runner, which enforces publication cutoffs
        on history and future rows before invoking the wrapped forecaster.
        """
        if not callable(model):
            raise ValueError("Expected a callable forecaster")
        return _Wrapped(self.steps, model)
