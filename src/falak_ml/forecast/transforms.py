# SPDX-License-Identifier: SUL-1.0
"""Fit reversible per-series transforms at each forecast origin."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast._types import Forecaster, ForecasterBase
from falak_ml import _arrays
from falak_ml.forecast import _shared
from falak_ml.forecast import _target_power
from falak_ml.forecast import _target_steps
from falak_ml.forecast import _validation
from falak_ml.forecast import differencing

# The default maximum number of first and seasonal differences.
_LIMITS = (2, 1)


@dataclasses.dataclass(frozen=True)
class _State:
    """Stores anchors in the order in which differences were taken."""

    anchors: list[np.ndarray]
    center: float
    spread: float
    log1p: bool
    power: _target_power.Power | None
    stages: _target_steps.Stages = ()

    def invert(self, values: np.ndarray) -> np.ndarray:
        """Recovers one complete path, including any release gap."""
        values = values * self.spread + self.center
        for index in range(len(self.anchors), 0, -1):
            values = (
                _target_steps.inverse(self.stages, index, values).copy()
                if self.stages
                else values
            )
            anchor = self.anchors[index - 1]
            size = len(anchor)
            for start in range(0, len(values), size):
                previous = anchor if not start else values[start - size : start]
                block = values[start : start + size]
                block += previous[: len(block)]
        return self.restore_levels(values)

    def restore_levels(self, values: np.ndarray) -> np.ndarray:
        """Undoes the transformations preceding the first difference."""
        values = _target_steps.inverse(self.stages, 0, values)
        if self.power is not None:
            return self.power.restore(values)
        return np.expm1(values) if self.log1p else values


def _location(values: np.ndarray, scale: str | bool) -> tuple[float, float]:
    """Computes the location and scale using only the training slice."""
    if scale == "robust":
        lower, middle, upper = np.quantile(values, [0.25, 0.5, 0.75])
        return middle, (upper - lower) or 1.0
    if scale == "minmax":
        return values.min(), np.ptp(values) or 1.0
    if scale == "mean_abs":
        return 0.0, np.abs(values).mean() or 1.0
    if scale:
        return values.mean(), values.std() or 1.0
    return 0.0, 1.0


def _align_releases(history: pd.DataFrame, panel: pd.DataFrame) -> None:
    """Preserves release cutoffs when differencing trims the training grid."""
    if "forecast_inputs" in history.attrs:
        schema, features = history.attrs["forecast_inputs"]
        retained = tuple(
            (name, _shared.Shared(values[index] for index in panel.index))
            for name, values in features
        )
        panel.attrs["forecast_inputs"] = _shared.Shared((schema, retained))
    for key in ("forecast_releases", "forecast_known_at"):
        if key not in history.attrs:
            continue
        times = pd.Series(pd.DatetimeIndex(history.attrs[key]))
        if key == "forecast_releases":
            # A difference may still depend on a delayed, trimmed observation.
            times = times.groupby(history["unique_id"]).cummax()
        panel.attrs[key] = _shared.Shared(times.loc[panel.index])


@dataclasses.dataclass(frozen=True)
class _Transform(ForecasterBase):
    """Applies one recipe independently to every series."""

    model: Forecaster
    lags: tuple[int, ...] | None
    season: int | None
    log1p: bool
    scale: str | bool
    selector: differencing.Selector | None
    boxcox: bool
    transformer: Any
    stages: _target_steps.Stages = ()

    def _fit(
        self, history: pd.DataFrame, *, align: bool = True
    ) -> tuple[pd.DataFrame, dict]:
        """Keeps a common calendar when requested by a panel forecaster."""
        states = {}
        kept = []
        history = history.reset_index(drop=True)
        targets = history["y"].to_numpy(dtype=float)
        rows = history.groupby("unique_id", sort=False).indices
        for name in history["unique_id"].unique():
            with _target_power.naming(name):
                values, states[name] = self._learn(targets[rows[name]])
            kept.append((rows[name][-len(values) :], values))
        if align:
            size = min(len(values) for _, values in kept)
            kept = [(index[-size:], values[-size:]) for index, values in kept]
        index, values = map(np.concatenate, zip(*kept, strict=True))
        panel = history.iloc[index].assign(y=values)
        _align_releases(history, panel)
        return panel.reset_index(drop=True), states

    def _learn(self, values: np.ndarray) -> tuple[np.ndarray, _State]:
        """Fits every step on one series and returns what the model sees."""
        power = None
        if self.boxcox:
            values, power = _target_power.box_cox(values)
        if self.log1p:
            if np.any(values <= -1):
                raise ValueError(
                    f"log1p requires targets above -1, found {values.min():g}"
                )
            values = np.log1p(values)
        lags = self.lags
        if self.selector is not None:
            lags = self.selector.choose(values)
        elif lags is None:
            lags = differencing.automatic(values, self.season)
        values, anchors, stages = _target_steps.learn(values, lags, self.stages)
        center, spread = _location(values, self.scale)
        state = _State(anchors, center, spread, self.log1p, power, stages)
        return (values - center) / spread, state

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Runs the candidate on transformed targets and restores its output."""
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            try:
                history, applied = _target_power.fit_global(
                    self.transformer, history
                )
                panel, states = self._fit(
                    history,
                    align=not history.attrs.get("forecast_unequal_starts"),
                )
            except FloatingPointError as error:
                raise ValueError("Transform exceeds numeric range") from error
        result = self.model(panel, future, freq=freq)
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            try:
                frame = _restore(result, states)
                if applied is not None:
                    frame["prediction"] = _target_power.column(
                        applied.inverse_transform,
                        frame["prediction"].to_numpy(),
                    )
                return frame
            except FloatingPointError as error:
                raise ValueError("Transform exceeds numeric range") from error


def _restore(result: pd.DataFrame, states: dict[str, _State]) -> pd.DataFrame:
    """Restores point forecasts or individual paths in chronological order."""
    if (
        not isinstance(result, pd.DataFrame)
        or not result.columns.is_unique
        or not {"unique_id", "ds", "prediction"}.issubset(result.columns)
        or pd.api.types.infer_dtype(result["prediction"])
        not in {"floating", "integer", "mixed-integer-float"}
    ):
        raise ValueError("Expected numeric predictions on the forecast grid")
    keys = ["unique_id"]
    if "sample" in result:
        keys.append("sample")
    if "quantile" in result:
        if any(state.anchors for state in states.values()):
            raise ValueError(
                "Differencing requires point forecasts or complete sample paths"
            )
        keys.append("quantile")
    frame = result.sort_values([*keys, "ds"], ignore_index=True)
    if set(frame["unique_id"]) != set(states):
        raise ValueError("Expected predictions for every training series")
    values = _arrays.numeric(
        frame["prediction"].to_numpy(), (len(frame),), "predictions"
    ).copy()
    for positions in frame.groupby(
        keys, sort=False, dropna=False
    ).indices.values():
        state = states[frame["unique_id"].iat[positions[0]]]
        values[positions] = state.invert(values[positions])
    frame["prediction"] = values
    return frame


def _check(
    model: Any, log1p: Any, scale: Any, boxcox: Any, transformer: Any
) -> None:
    """Rejects options that no recipe accepts, whichever lags are chosen."""
    if not callable(model) or not isinstance(log1p, bool):
        raise ValueError("Expected a callable model and a boolean log1p")
    _target_power.check_scale(scale)
    if not isinstance(boxcox, bool) or (log1p and boxcox):
        raise ValueError("Choose at most one of log1p and boxcox")
    if transformer is not None and (
        log1p or boxcox or not _target_power.invertible(transformer)
    ):
        raise ValueError("Use an invertible global_transformer alone")


def _stepped(
    recipe: _Transform,
    steps: abc.Sequence[Any],
    differences: Any,
    season_length: Any,
    limits: tuple[int, int],
) -> _Transform:
    """Uses ordered steps when every built-in transform keeps its default."""
    if (
        not isinstance(differences, (tuple, list))
        or differences
        or recipe.boxcox
        or recipe.log1p
        or recipe.scale
        or season_length is not None
        or limits != _LIMITS
    ):
        raise ValueError("Use steps instead of built-in local transforms")
    lags, stages = _target_steps.split(steps)
    return dataclasses.replace(recipe, lags=lags, stages=stages)


def _orders(
    differences: Any, season_length: Any
) -> tuple[tuple[int, ...] | None, int | None]:
    """Returns fixed lags, or None and the period to check at each origin."""
    if season_length is not None:
        season_length = _validation.positive(season_length, "season_length")
    if isinstance(differences, str):
        if differences != "auto":
            raise ValueError("Expected differencing lags, 'auto' or 'kpss'")
        return None, season_length
    if season_length is not None:
        raise ValueError("season_length requires automatic differences")
    if not isinstance(differences, abc.Sequence):
        differences = (differences,)
    lags = tuple(
        _validation.positive(lag, "differences") for lag in differences
    )
    return lags, None


def transform(
    model: Forecaster,
    *,
    differences: int | abc.Sequence[int] | str = (),
    season_length: int | str | None = None,
    max_diffs: int = 2,
    max_seasonal_diffs: int = 1,
    global_transformer: Any = None,
    steps: abc.Sequence[Any] | None = None,
    boxcox: bool = False,
    log1p: bool = False,
    scale: str | bool = False,
) -> _Transform:
    """Fits target transformations on the released history at each origin.

    Args:
        model: Point, sample or quantile forecaster. Differencing requires a
            point or sample model because marginal quantiles do not add.
        differences: Lag or ordered lags, such as (1, 7). The default leaves
            levels unchanged. "auto" takes the seasonal lag or lag one,
            whichever carries old values forward better, if the changes
            have less than half the variance of the levels.
            "kpss" selects seasonal differences by strength and first
            differences by a 5% level-stationarity test.
        season_length: Period for automatic seasonal differencing. With
            "kpss", use "auto" to infer a period independently per series.
        max_diffs: Maximum first differences to select with "kpss".
        max_seasonal_diffs: Maximum seasonal differences with "kpss".
        global_transformer: Invertible scikit-learn transformer for the
            combined target column. Must preserve row order and, for
            quantiles, be increasing. Choose one of this, boxcox and log1p.
        steps: Ordered per-series invertible scikit-learn transformers and
            positive differencing lags. Applied after global_transformer.
            Replaces differences, scale, log1p and boxcox. Each transformer
            must map a single column pointwise, and preserve order for
            quantile models.
        boxcox: Fit a local Box-Cox power on strictly positive values.
        log1p: Apply log(1+y) before differencing. Requires y above -1.
        scale: True or "standard" for mean and standard deviation, "robust"
            for median and interquartile range, "minmax" for range scaling,
            "mean_abs" to divide by the mean absolute value, or False to
            leave the transformed target unscaled.

    Returns:
        A reusable forecaster returning predictions in the original units.
        A log-transformed point estimate is inverted without bias correction.
    """
    _check(model, log1p, scale, boxcox, global_transformer)
    recipe = _Transform(
        model, None, None, log1p, scale, None, boxcox, global_transformer
    )
    limits = (max_diffs, max_seasonal_diffs)
    if steps is not None:
        return _stepped(recipe, steps, differences, season_length, limits)
    selector = differencing.Selector(season_length, *limits)
    if isinstance(differences, str) and differences == "kpss":
        return dataclasses.replace(recipe, selector=selector)
    if limits != _LIMITS:
        raise ValueError("Automatic difference limits require 'kpss'")
    lags, season = _orders(differences, season_length)
    return dataclasses.replace(recipe, lags=lags, season=season)
