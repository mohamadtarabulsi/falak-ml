# SPDX-License-Identifier: SUL-1.0
"""Compose timestamp encoders and fit their scaling on released history."""

from __future__ import annotations
import os

from collections import abc
import dataclasses
import numbers
import zoneinfo

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _encoder_archive
from falak_ml.forecast import _neural_windows
from falak_ml.forecast import _ragged
from falak_ml.forecast import _shared
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation
from falak_ml.forecast import objects
from falak_ml.forecast.calendar_lags import offset
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import Panel, _timestamps
from falak_ml.forecast.time_features import _encode, _names

_Function = abc.Callable[[pd.Timestamp], float]


def _steps(
    dates: pd.DatetimeIndex, anchor: pd.Timestamp, freq: str
) -> np.ndarray:
    """Count UTC grid steps even for variable-length months and quarters."""
    rule = _frequencies.rule(freq)
    message = f"Expected dates on the fitted {freq} grid"
    if isinstance(rule, _frequencies.FIXED):
        # Python integers avoid overflow across the nanosecond epoch.
        stride = rule.nanos
        values = []
        for date in dates:
            count, extra = divmod(date.value - anchor.value, stride)
            if extra or abs(count) > 2**53:
                raise ValueError(message)
            values.append(count)
        return np.asarray(values, dtype=float)
    grid = pd.date_range(
        min(anchor, dates.min()), max(anchor, dates.max()), freq=rule
    )
    indices = grid.get_indexer(dates)
    if anchor not in grid or (indices < 0).any():
        raise ValueError(message)
    return (indices - grid.get_loc(anchor)).astype(float)


def _custom(function: _Function, date: pd.Timestamp, key: str) -> float:
    """Keep user functions scalar so future horizons cannot affect history."""
    result = function(date)
    if isinstance(result, np.bool_):
        return float(result)
    if not isinstance(result, numbers.Real) or isinstance(
        result, np.timedelta64
    ):
        raise ValueError(f"Expected one real value per timestamp for {key}")
    return float(result)


@dataclasses.dataclass(frozen=True)
class _Plan:
    """Frozen field order and timestamp functions for a particular calendar."""

    freq: str
    anchor: pd.Timestamp
    timezone: str
    cyclic: tuple[str, ...]
    calendar: tuple[str, ...]
    position: bool
    functions: tuple[tuple[str, _Function], ...]

    def values(self, stamps: pd.Series) -> pd.DataFrame:
        """Evaluate once per distinct instant, then restore input row order."""
        dates = pd.DatetimeIndex(stamps.unique())
        fields = _encode(dates, self.cyclic, self.timezone, "cyclic")
        if self.calendar:
            continuous = _encode(
                dates, self.calendar, self.timezone, "continuous"
            )
            fields = pd.concat([fields, continuous], axis=1)
        if self.position:
            fields["time_position"] = _steps(dates, self.anchor, self.freq)
        if self.functions:
            local = dates.tz_localize("UTC").tz_convert(
                zoneinfo.ZoneInfo(self.timezone)
            )
            for name, function in self.functions:
                key = f"time_{name}"
                if key in fields or key.endswith("_at"):
                    raise ValueError(
                        f"Duplicate or reserved encoder column {key}"
                    )
                fields[key] = [_custom(function, date, key) for date in local]
        if not fields.columns.is_unique:
            raise ValueError("Duplicate encoder columns")
        if fields.empty or not np.isfinite(fields.to_numpy()).all():
            raise ValueError("Expected at least one finite feature per date")
        return fields.loc[stamps.to_numpy()]


def _source(data: DataSource | Panel) -> pd.DataFrame:
    """Unwrap a panel without including any unknown outcomes."""
    return data.frame if isinstance(data, Panel) else read_data(data)


def _collisions(frame: pd.DataFrame, columns) -> None:
    """Prevent a generated column from shadowing an existing input."""
    overlap = frame.columns.intersection(columns)
    if len(overlap):
        raise ValueError(f"Encoder columns already exist: {list(overlap)}")


@dataclasses.dataclass(frozen=True)
class FittedEncoder:
    """Reusable generated features with a fixed time origin and scale.

    Attributes:
        columns: Numeric features in generation order.
        center: History means, or zeros if scaling is disabled.
        scale: Population standard deviations, with one for constant fields.
        known_at: Last target release used to fit this encoder, in UTC.
    """

    columns: tuple[str, ...]
    center: tuple[float, ...]
    scale: tuple[float, ...]
    known_at: pd.Timestamp
    _plan: _Plan = dataclasses.field(repr=False)

    @objects.writes
    def save(
        self, path: str | os.PathLike[str], *, data_only: bool = False
    ) -> None:
        """Save fitted features and their release cutoff.

        Built-in features are saved as JSON. Custom timestamp functions are
        saved as Python objects, which load only with trusted=True, or
        rejected with data_only=True. A failed save leaves an existing file
        untouched.
        """
        with objects.fallback(self, path, data_only):
            _encoder_archive.save(path, self, self._plan)

    @classmethod
    @objects.reads
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        trusted: bool = False,
        sha256: str | None = None,
    ) -> FittedEncoder:
        """Restore a built-in encoder without reading its training rows."""
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        return cls(*_encoder_archive.load(path, _Plan))

    def transform(
        self, data: DataSource | Panel, *, past: bool = False
    ) -> pd.DataFrame:
        """Append features to the supplied rows, retaining IDs and metadata.

        The default raises the common known_at to at least the fit cutoff.
        Use past=True only for observed channels passed to the past argument
        of a model. A Panel supplies its labeled rows.
        """
        source = _source(data)
        if "ds" not in source or source.empty:
            raise ValueError("Expected timestamps in ds")
        _collisions(source, self.columns)
        result = source.copy()
        features = self._plan.values(_timestamps(result["ds"]))
        with np.errstate(over="ignore"):
            values = (features.to_numpy() - self.center) / self.scale
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite scaled features")
        result[list(self.columns)] = values
        if not past:
            if "known_at" in result:
                stamps = _timestamps(result["known_at"])
                result["known_at"] = stamps.clip(lower=self.known_at)
            else:
                result["known_at"] = self.known_at
        return result

    def future(self, data: DataSource) -> pd.DataFrame:
        """Encode a future grid, including any required publication bridge."""
        frame = read_data(data)
        if "y" in frame and frame["y"].notna().any():
            raise ValueError("Future inputs must not contain observed y")
        return self.transform(frame.drop(columns="y", errors="ignore"))


def _prefix(
    source: pd.DataFrame,
    freq: str,
    origin: pd.Timestamp | None,
    validation_windows: int,
    block_size: int,
) -> pd.DataFrame:
    """Exclude validation blocks and the unreleased tail preceding them."""
    windows = _neural_windows.settings("cpu", validation_windows, None, 0)[1]
    block = _validation.positive(block_size, "block_size")
    rows = source.copy()
    if "available_at" not in rows:
        rows["available_at"] = rows.attrs.get("forecast_releases", rows["ds"])
    training, _ = _ragged.checked_history(rows, freq, (), (), (), ())
    if origin is None:
        origin = training["origin"].max()
    else:
        origin = _timestamps(pd.Series([origin])).iloc[0]
    if (training["available_at"] >= origin).any():
        raise ValueError("Expected all history released before origin")
    if windows:
        if training.groupby("unique_id")["ds"].max().nunique() != 1:
            raise ValueError("Validation requires a common end date")
        stop, _ = _neural_windows.splits(training, windows, block, False)[0]
        training = training[
            training["ds"].isin(np.unique(training["ds"])[:stop])
        ]
        if training.empty:
            raise ValueError("No released history before validation")
    return training


def _fields(names: abc.Sequence[str], freq: str) -> tuple[str, ...]:
    """Accept an empty group or validate nonempty calendar names."""
    if (
        isinstance(names, abc.Sequence)
        and not isinstance(names, str)
        and not names
    ):
        return ()
    return _names(names, freq)


@dataclasses.dataclass(frozen=True)
class SequentialEncoder:
    """Define timestamp features for repeated forecasting.

    Attributes:
        cyclic: Calendar fields encoded as sine/cosine pairs.
        calendar: Continuous calendar fields, as in time_features.
        position: Include signed steps from the last fit timestamp.
        custom: Named functions of a single local timestamp.
        timezone: IANA time zone used for calendar fields and custom functions.
        scale: Standardize each generated column across training rows.
    """

    cyclic: abc.Sequence[str] = ()
    calendar: abc.Sequence[str] = ()
    position: bool = False
    custom: abc.Mapping[str, _Function] = dataclasses.field(
        default_factory=dict
    )
    timezone: str = "UTC"
    scale: bool = True

    def _check(self) -> None:
        """Rejects settings of the wrong type."""
        if not isinstance(self.position, bool) or not isinstance(
            self.scale, bool
        ):
            raise ValueError("position and scale must be booleans")
        if not isinstance(self.custom, abc.Mapping) or not all(
            isinstance(name, str) and name.isidentifier() and callable(function)
            for name, function in self.custom.items()
        ):
            raise ValueError("Expected named custom timestamp functions")

    def fit(
        self,
        history: DataSource | Panel,
        *,
        freq: str | None = None,
        origin: pd.Timestamp | None = None,
        validation_windows: int = 0,
        block_size: int = 1,
    ) -> FittedEncoder:
        """Fit generated features on a panel of published observations.

        Args:
            history: Observed y and ds, optionally unique_id and available_at.
            freq: Frequency, defaulting to the Panel frequency or daily.
            origin: Exclusive publication cutoff. Defaults to the first grid
                date after the last observation.
            validation_windows: Hold back this many final blocks, including
                any earlier data awaiting publication at validation start.
            block_size: Periods per validation block.

        Returns:
            An encoder reusable on future timestamps without refitting.
        """
        self._check()
        if freq is None:
            freq = history.freq if isinstance(history, Panel) else "D"
        offset(freq)
        source = _source(history)
        if "ds" not in source:
            raise ValueError("Expected timestamps in ds")
        rows = _prefix(source, freq, origin, validation_windows, block_size)
        plan = _Plan(
            freq,
            rows["ds"].max(),
            self.timezone,
            _fields(self.cyclic, freq),
            _fields(self.calendar, freq),
            self.position,
            tuple(self.custom.items()),
        )
        values = plan.values(rows["ds"])
        _collisions(source, values.columns)
        matrix = values.to_numpy()
        center = np.zeros(matrix.shape[1])
        scale = np.ones_like(center)
        if self.scale:
            with np.errstate(over="ignore", invalid="ignore"):
                center = matrix.mean(axis=0)
                scale = matrix.std(axis=0)
            constant = np.all(matrix == matrix[0], axis=0)
            center[constant] = matrix[0, constant]
            scale[constant] = 1.0
            if not np.isfinite(scale).all():
                raise ValueError("Nonfinite fit statistics")
            scale[scale == 0] = 1.0
        return FittedEncoder(
            tuple(values.columns),
            tuple(center.tolist()),
            tuple(scale.tolist()),
            rows["available_at"].max(),
            plan,
        )

    def wrap(self, model: Forecaster) -> Forecaster:
        """Fit at every origin in run or backtest, then call the given model."""
        if not callable(model):
            raise ValueError("Expected a callable model")
        self._check()
        return _Encoded(self, model)


@dataclasses.dataclass(frozen=True)
class _Encoded:
    """A forecaster with fold-local scaling and covariate release metadata."""

    encoder: SequentialEncoder
    model: Forecaster

    def __call__(self, history, future, *, freq):
        fitted = self.encoder.fit(
            history,
            freq=freq,
            origin=future.attrs.get("forecast_origin"),
            validation_windows=getattr(self.model, "validation_windows", 0),
            block_size=getattr(self.model, "block_size", 1),
        )
        observed = fitted.transform(history, past=True)
        # Calendar inputs are available in advance. Their scaling is fitted
        # inside this fold, so keep external releases for historical examples.
        observed.attrs.setdefault(
            "forecast_known_at",
            _shared.Shared([history["ds"].min()] * len(history)),
        )
        ahead = fitted.transform(future, past=True)
        return self.model(observed, ahead, freq=freq)


def own_functions(recipe) -> abc.Iterator[tuple[str, _Function, str]]:
    """Yields the user's date functions in a recipe with their time zone.

    Each comes with the name of the column that the model receives.
    """
    while recipe is not None:
        if isinstance(recipe, _Encoded):
            encoder = recipe.encoder
            for name, function in encoder.custom.items():
                yield f"time_{name}", function, encoder.timezone
        recipe = getattr(recipe, "model", None)
