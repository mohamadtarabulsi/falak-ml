# SPDX-License-Identifier: SUL-1.0
"""Direct regression with independently released and lagged covariates."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from sklearn import base

from falak_ml.forecast._types import ForecasterBase
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _validation
from falak_ml.forecast import runner
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.fitted import _training_leads
from falak_ml.forecast.panel import (
    prepare,
    _RESERVED,
    _calendar,
    _numbers,
    _series_ids,
    _timestamps,
)
from falak_ml.forecast.regression import _checked, regression

_LagMap = abc.Mapping[str, abc.Sequence[int]]
_KEYS = ["unique_id", "ds"]


def _offsets(
    offsets: abc.Sequence[int], *, past: bool = False
) -> tuple[int, ...]:
    """Preserves each column's offset order without silent coercion."""
    if (
        not isinstance(offsets, abc.Sequence)
        or not offsets
        or any(
            isinstance(key, (bool, np.timedelta64))
            or not isinstance(key, (int, np.integer))
            or (past and key >= 0)
            for key in offsets
        )
        or len(offsets) != len(set(offsets))
    ):
        raise ValueError(
            "Use distinct integer offsets, strictly negative for past_lags"
        )
    return tuple(map(int, offsets))


@dataclasses.dataclass(frozen=True)
class _Driver:
    """One external signal, its publication clock and signed offsets."""

    name: str
    clock: str
    offsets: tuple[int, ...]
    future: bool


def _drivers(
    data: pd.DataFrame, past: _LagMap | None, future: _LagMap | None
) -> tuple[_Driver, ...]:
    """Resolves each publication column before any training."""
    result = {}
    for mapping, observed in ((past, True), (future, False)):
        if mapping is None:
            continue
        if not isinstance(mapping, abc.Mapping):
            raise TypeError("Expected a mapping from columns to offsets")
        for name, offsets in mapping.items():
            if (
                not isinstance(name, str)
                or not name.strip()
                or name in _RESERVED
                or name.endswith("_known_at")
                or name not in data
                or name in result
            ):
                raise ValueError("Expected distinct covariate names in data")
            clock = f"{name}_known_at"
            if clock not in data:
                clock = "known_at"
            if clock not in data:
                if not observed:
                    raise ValueError(f"Missing {name}_known_at or known_at")
                clock = "ds"
            result[name] = _Driver(
                name, clock, _offsets(offsets, past=observed), not observed
            )
    return tuple(result.values())


def _source(data: pd.DataFrame, drivers: tuple[_Driver, ...]) -> pd.DataFrame:
    """Snapshots just the selected columns and normalizes keys once."""
    names = dict.fromkeys(key for d in drivers for key in (d.name, d.clock))
    source = data[list(names)].copy()
    source["unique_id"] = _series_ids(data)
    source["ds"] = _timestamps(data["ds"])
    if source.duplicated(_KEYS).any():
        raise ValueError("Duplicate covariate keys")
    return source.set_index(_KEYS, drop=False)


@dataclasses.dataclass(frozen=True)
class _Origins:
    """Training decisions and the final prediction for a single window."""

    ids: pd.Index
    dates: pd.DatetimeIndex
    cutoffs: np.ndarray
    selected: np.ndarray
    freq: str

    def driver(
        self, source: pd.DataFrame, driver: _Driver, offset: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Looks up values at exact calendar offsets and checks each clock."""
        try:
            start = self.dates[0] + offset * self.dates.freq
        except (ValueError, OverflowError) as error:
            raise ValueError("Covariate offset outside calendar") from error
        dates = _calendar(start, len(self.dates), self.freq)[self.selected]
        keys = pd.MultiIndex.from_product((self.ids, dates), names=_KEYS)
        rows = source.reindex(keys)
        shape = (len(self.ids), len(dates))
        if rows["ds"].isna().any():
            raise ValueError(f"Missing covariate rows for {driver.name}")
        releases = _timestamps(rows[driver.clock]).to_numpy().reshape(shape)
        eligible = releases < self.cutoffs
        if not eligible[:, -1].all():
            raise ValueError(
                f"{driver.name} at offset {offset} must be known strictly "
                "before the forecast origin"
            )
        # Unpublished observations never enter the regressor, even when
        # their final revised values are already present in the source.
        values = np.zeros(shape)
        values[eligible] = _numbers(rows.loc[eligible.ravel(), driver.name])
        return values, eligible


def _grid(
    history: pd.DataFrame,
    future: pd.DataFrame,
    freq: str,
    width: int,
    block: int,
) -> tuple[_Origins, np.ndarray]:
    """Replays the current publication gap at every training decision."""
    frame = history[_KEYS].copy()
    frame["release"] = history.attrs.get("forecast_releases", history["ds"])
    frame = frame.sort_values(_KEYS)
    ids = pd.Index(frame["unique_id"].unique())
    count = len(history) // len(ids)
    dates = _calendar(
        frame["ds"].iloc[0], count + len(future) // len(ids), freq
    )
    origin = future.attrs.get("forecast_origin", dates[count])
    if origin not in dates[count:]:
        raise ValueError("forecast_origin must belong to the future grid")
    bridge = dates.get_loc(origin) - count
    anchors = dates[width : count + 1]
    cutoffs = dates[width + bridge : count + bridge + 1].to_numpy()
    releases = _timestamps(frame["release"]).to_numpy().reshape(len(ids), count)
    if (releases < dates[:count].to_numpy()).any() or (
        releases >= cutoffs[-1]
    ).any():
        raise ValueError(
            "Target must be released on or after ds and before forecast_origin"
        )
    published = np.maximum.accumulate(releases, axis=1)
    keep = published[:, width - 1 :] < cutoffs
    # Only decisions with a complete output block can train a shared fit.
    # The final decision is always a prediction. Ignore dates in between.
    selected = np.r_[0 : len(anchors) - block, len(anchors) - 1]
    return (
        _Origins(ids, anchors, cutoffs[selected], selected, freq),
        keep[:, selected],
    )


@dataclasses.dataclass(frozen=True)
class _CovariateRegression(ForecasterBase):
    """Forecasts each lead with the same fixed-origin design."""

    source: pd.DataFrame
    drivers: tuple[_Driver, ...]
    lags: tuple[int, ...]
    estimator: Any
    horizon: int = 0
    shift: int = 0

    def predict(
        self,
        data: DataSource,
        *,
        horizon: int,
        output_chunk_shift: int = 0,
        freq: str = "D",
        max_history: int | None = None,
    ) -> pd.DataFrame:
        """Predicts a contiguous block, training all leads at shared origins.

        The first output is output_chunk_shift steps after the forecast
        origin. Future lags reference that first output. Past and target lags
        remain anchored to the end of the history available at the origin.
        """
        return self._evaluate(
            data, horizon, output_chunk_shift, freq, max_history, 0, None
        )

    def backtest(
        self,
        data: DataSource,
        *,
        horizon: int,
        windows: int,
        step: int | None = None,
        output_chunk_shift: int = 0,
        freq: str = "D",
        max_history: int | None = None,
    ) -> pd.DataFrame:
        """Replays predict at earlier origins, returning forecasts and actuals.

        By default origins are spaced by the number of scored leads. Each
        decision uses its own reporting delay and publication cutoffs.
        """
        return self._evaluate(
            data,
            horizon,
            output_chunk_shift,
            freq,
            max_history,
            _validation.positive(windows, "windows"),
            step,
        )

    def _evaluate(self, data, horizon, shift, freq, max_history, windows, step):
        """Routes historical and live blocks through the same panel checks."""
        horizon = _validation.positive(horizon, "horizon")
        leads = _training_leads(horizon, "direct", shift)
        shift = leads[0] - 1
        recipe = dataclasses.replace(self, horizon=horizon, shift=shift)
        past, future = runner.evaluate(
            prepare(data, freq=freq),
            {"regression": recipe},
            horizon,
            windows,
            step,
            max_history,
            level=None,
            calibration_window=None,
            ensemble=False,
            select=False,
            live=not windows,
            output_chunk_shift=shift,
        )
        return past if windows else future

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Fits on published examples, preserving output row order."""
        grid = features.aligned_panel(history, future, freq, False)
        if grid.known.shape[-1]:
            raise ValueError("Pass inputs via covariates and leave known empty")
        size, count = grid.targets.shape
        gap = grid.horizon - self.horizon if self.horizon else 0
        offsets = [
            (driver, offset + (gap if driver.future else 0))
            for driver in self.drivers
            for offset in driver.offsets
        ]
        width = max((*self.lags, *(-offset for _, offset in offsets)))
        if count < width + grid.horizon:
            raise ValueError("Too little history for requested lags and leads")
        block = grid.horizon if self.horizon else 1
        origins, keep = _grid(history, future, freq, width, block)
        columns = [
            grid.targets[:, width - lag + origins.selected] for lag in self.lags
        ]
        for driver, offset in offsets:
            values, eligible = origins.driver(self.source, driver, offset)
            keep &= eligible
            columns.append(values)
        design = np.stack(columns, axis=2)
        skipped = gap if self.shift else 0
        predictions = np.empty((size, grid.horizon - skipped))
        for lead in range(skipped + 1, grid.horizon + 1):
            train = count - width + 1 - max(lead, block)
            usable = keep[:, :train]
            if not usable.any(axis=1).all():
                raise ValueError(
                    f"Each ID needs released training examples for lead {lead}"
                )
            model = base.clone(self.estimator)
            model.fit(
                design[:, :train][usable],
                grid.targets[:, width + lead - 1 : width + lead - 1 + train][
                    usable
                ],
            )
            predictions[:, lead - 1 - skipped] = _checked(
                model, design[:, -1].copy()
            )
        selected = np.tile(np.arange(grid.horizon) >= skipped, size)
        return (
            grid.keys.loc[selected]
            .assign(prediction=predictions.ravel())
            .sort_index()
        )


def covariate_regression(
    covariates: pd.DataFrame | None = None,
    *,
    past_lags: _LagMap | None = None,
    future_lags: _LagMap | None = None,
    lags: abc.Sequence[int] = (1, 2, 7),
    estimator: Any = None,
) -> _CovariateRegression:
    """Builds a pooled direct regression with per-input signed offsets.

    The generic runner counts all offsets from the first unknown target
    date. The returned model's own predict and backtest methods count future
    offsets from the first requested output, including any planning gap.
    Past and target lags always reference the first unknown target date.
    The forecast decision may be later when target reporting is delayed.
    Historical examples whose inputs were unavailable at their own decision
    time are excluded. Unavailable inputs at prediction time raise an error.

    Args:
        covariates: Separate table with ds, optional unique_id and selected
            numeric drivers. Each driver uses its own <name>_known_at column
            when present, then a shared known_at. The table is copied once.
            Leave it out to use target lags alone.
        past_lags: Observed columns mapped to strictly negative offsets.
            Without a publication column the observation time is ds.
        future_lags: Preannounced columns mapped to signed offsets. Each
            needs a publication column. Zero selects the reference date.
        lags: Distinct positive target lags. One uses the last observed y.
        estimator: Cloneable scikit-learn regressor. Defaults to Ridge with
            standardized features. Each lead fits a fresh pooled estimator.

    Returns:
        A forecast callable for predict, backtest, run or auto_forecast.
        Pass targets to the runner and leave its known parameter empty.
        Use its predict and backtest methods to train all leads on shared
        origins and anchor future lags to a shifted first output date.

    Raises:
        ValueError: If keys, drivers, lag choices or the estimator are invalid.
        TypeError: If the input table or lag mappings have the wrong type.
    """
    if covariates is None:
        covariates = pd.DataFrame({"ds": pd.DatetimeIndex([])})
    if not isinstance(covariates, pd.DataFrame):
        raise TypeError("Expected covariates as a DataFrame")
    if not covariates.columns.is_unique or "ds" not in covariates:
        raise ValueError("Covariates require unique columns including ds")
    drivers = _drivers(covariates, past_lags, future_lags)
    if not drivers and not covariates.empty:
        raise ValueError(
            "Supply at least one lagged covariate, or leave out covariates "
            "to use target lags alone"
        )
    learner = regression(estimator, lags=lags, windows=(), ewm=())
    return _CovariateRegression(
        _source(covariates, drivers),
        drivers,
        _offsets(learner.spec.lags),
        learner.estimator,
    )
