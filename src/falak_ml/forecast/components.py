# SPDX-License-Identifier: SUL-1.0
"""Interchange for dense series with time, component and sample axes."""

from collections import abc
import importlib
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _component_archive
from falak_ml.forecast import _component_frames as frames
from falak_ml.forecast import _component_index
from falak_ml.forecast import _component_math
from falak_ml.forecast import _component_ops
from falak_ml.forecast import _component_resample
from falak_ml.forecast import _component_stats
from falak_ml.forecast import _component_time
from falak_ml.forecast import panel
from falak_ml.forecast import scoring
from falak_ml.forecast.joint import _draws
from falak_ml.forecast.panel import _series_ids, _timestamps

_AXES = ("time", "component", "sample")
_Axes = abc.Sequence[str]


def _axes(names, rank):
    """Requires a time coordinate and unambiguous dimension names."""
    if not 1 <= rank <= 3:
        raise ValueError("Expected one to three axes")
    if names is None:
        return _AXES[:rank]
    if (
        isinstance(names, str)
        or not isinstance(names, abc.Sequence)
        or len(names) != rank
        or not all(name in _AXES for name in names)
        or "time" not in names
        or len(set(names)) != rank
    ):
        raise ValueError("Expected distinct time, component or sample axes")
    return tuple(names)


def _coordinates(labels, name):
    """Preserves mixed types until ID and date validation."""
    if isinstance(labels, str) or not pd.api.types.is_list_like(labels):
        raise ValueError(f"Expected a sequence of {name} labels")
    return pd.Series(labels, name=name)


def _releases(values, dates, size):
    """Checks one release timestamp per time and component."""
    if values is None:
        return None
    data = np.asanyarray(values)
    if data.ndim == 1:
        data = data[:, None]
    if data.shape != (len(dates), size) or np.ma.is_masked(data):
        raise ValueError("Expected available_at shaped (time, component)")
    times = _timestamps(pd.Series(data.ravel(), name="available_at"))
    if (times.to_numpy() < dates.repeat(size).to_numpy()).any():
        raise ValueError("available_at cannot precede ds")
    return times.to_numpy(copy=True).reshape(data.shape)


def _long(frame, value):
    """Checks axes, makes the time coordinate major and retains releases."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Expected a nonempty frame")
    if not isinstance(value, str) or value in {
        "unique_id",
        "ds",
        "sample",
        "available_at",
    }:
        raise ValueError("Expected a value column distinct from the keys")
    if isinstance(frame.index, pd.MultiIndex):
        frame = frame.reset_index()
    if not frame.columns.is_unique or not {"ds", value}.issubset(frame):
        raise ValueError("Expected unique columns including ds and the value")
    data = frame.copy().reset_index(drop=True)
    data["unique_id"] = _series_ids(data)
    data["ds"] = _timestamps(data["ds"])
    if "sample" not in data:
        data["sample"] = 0
    labels = data["sample"]
    if (
        labels.dtype.kind not in "iu"
        or labels.isna().any()
        or set(labels) != set(range(labels.nunique()))
    ):
        raise ValueError("Expected sample labels 0 through n-1")
    keys = ["ds", "unique_id", "sample"]
    if data.duplicated(keys).any() or len(data) != (
        data.ds.nunique() * data.unique_id.nunique() * labels.nunique()
    ):
        raise ValueError("Expected a complete grid without duplicate keys")
    if "available_at" in data:
        data["available_at"] = _timestamps(data["available_at"])
        reports = data[[*keys[:2], "available_at"]].drop_duplicates()
        if reports.duplicated(keys[:2]).any():
            raise ValueError("Expected the same release across samples")
    return data.sort_values(keys, ignore_index=True)


def _xarray():
    """Keeps xarray optional for NumPy and pandas users."""
    try:
        return importlib.import_module("xarray")
    except ImportError as error:
        raise ImportError(
            "Install xarray to use DataArray conversion"
        ) from error


class Components(
    _component_index.IndexMixin,
    _component_math.ArithmeticMixin,
    _component_ops.OperationsMixin,
    frames.FrameMixin,
    _component_archive.ArchiveMixin,
    _component_resample.ResampleMixin,
    _component_stats.DrawMixin,
    _component_time.TimeMixin,
):
    """Dense, aligned observations or draws with named series and UTC dates."""

    def __init__(
        self,
        values: npt.ArrayLike,
        *,
        dates: abc.Iterable[Any],
        components: abc.Iterable[str | int] = ("series",),
        axes: _Axes | None = None,
        available_at: npt.ArrayLike | abc.Sequence[Any] | None = None,
        static: pd.DataFrame | None = None,
    ) -> None:
        array = np.asanyarray(values)
        order = _axes(axes, array.ndim)
        if array.size == 0:
            raise ValueError("Expected nonempty axes")
        array = _arrays.numeric(array, array.shape)
        layout = tuple(order.index(key) for key in _AXES if key in order)
        shape = tuple(
            array.shape[order.index(key)] if key in order else 1
            for key in _AXES
        )
        self._values = array.transpose(layout).reshape(shape).copy()
        self._dates = pd.DatetimeIndex(_timestamps(_coordinates(dates, "ds")))
        labels = _series_ids(_coordinates(components, "unique_id").to_frame())
        self._components = tuple(labels)
        if self.shape[:2] != (len(self._dates), len(labels)):
            raise ValueError("Dates and components must match the array shape")
        if labels.duplicated().any():
            raise ValueError("Expected distinct component labels")
        if (
            not self._dates.is_monotonic_increasing
            or self._dates.has_duplicates
        ):
            raise ValueError("Expected strictly increasing dates")
        self._static = frames.static_table(static, self.components)
        self._available = _releases(available_at, self._dates, len(labels))

    @property
    def shape(self) -> tuple[int, int, int]:
        """Returns counts in time, component, sample order."""
        return self._values.shape

    @property
    def dates(self) -> pd.DatetimeIndex:
        """Returns independent time labels normalized to naive UTC."""
        return self._dates.copy(deep=True)

    @property
    def components(self) -> tuple[str, ...]:
        """Returns component labels in axis order, normalized to text."""
        return self._components

    @classmethod
    def from_array(
        cls,
        values: npt.ArrayLike,
        *,
        dates: abc.Iterable[Any],
        components: abc.Iterable[str | int] = ("series",),
        axes: _Axes | None = None,
        available_at: npt.ArrayLike | abc.Sequence[Any] | None = None,
        static: pd.DataFrame | None = None,
    ) -> "Components":
        """Imports one to three named axes of finite numeric values.

        Args:
            values: Dense numeric array of observations or simulations.
            dates: Strictly increasing timestamps, interpreted in UTC.
            components: Distinct series IDs, either strings or integers.
            axes: Dimension names, defaulting to the first N names in
                ("time", "component", "sample"). Omitted axes have size one.
            available_at: Optional release grid in (time, component) order.
            static: Fixed attributes indexed by component ID.

        Returns:
            An independent copy in canonical axis order.
        """
        return cls(
            values,
            dates=dates,
            components=components,
            axes=axes,
            available_at=available_at,
            static=static,
        )

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        *,
        value: str = "y",
        static: abc.Sequence[str] | None = None,
    ) -> "Components":
        """Reads long rows or a MultiIndex named ds, unique_id and/or sample.

        Missing unique_id or sample implies one component or one draw.
        Rows sort by time, exported order or string ID, and sample number.
        List fixed attribute names in static, or use an in-memory export
        that records these names. Other columns except available_at are
        discarded.
        """
        data = frames.ordered(_long(frame, value))
        attributes = frames.read_static(data, static, value)
        dates = data.ds.unique()
        ids = data.unique_id.unique()
        releases = None
        if "available_at" in data:
            releases = data.loc[data["sample"] == 0, "available_at"]
            releases = releases.to_numpy().reshape(len(dates), len(ids))
        values = data[value].to_numpy().reshape(len(dates), len(ids), -1)
        return cls(
            values,
            dates=dates,
            components=ids,
            available_at=releases,
            static=attributes,
        )

    @classmethod
    def from_samples(cls, frame: pd.DataFrame) -> "Components":
        """Extracts predictions for one model and one origin, without outcomes.

        Forecast metadata is discarded. Require consecutive leads starting
        at one so that re-exporting preserves the original horizon labels.
        """
        grid, draws = _draws(frame)
        if len(draws) != 1 or grid.origin.nunique() != 1:
            raise ValueError("Select exactly one model and one origin")
        leads = grid.horizon.unique()
        if set(leads) != set(range(1, len(leads) + 1)):
            raise ValueError("Expected consecutive horizons starting at one")
        return cls.from_frame(
            frame[["unique_id", "ds", "sample", "prediction"]],
            value="prediction",
        )

    @classmethod
    def from_xarray(cls, array: Any) -> "Components":
        """Reads a DataArray with named axes and release coordinates."""
        if not isinstance(array, _xarray().DataArray):
            raise ValueError("Expected an xarray DataArray")
        axes = _axes(array.dims, array.ndim)
        if not set(axes).difference({"sample"}).issubset(array.coords):
            raise ValueError("Missing time or component coordinates")
        if "sample" in axes:
            labels = array.get_index("sample")
            if labels.dtype.kind not in "iu" or not np.array_equal(
                labels, np.arange(array.sizes["sample"])
            ):
                raise ValueError("Expected ordered zero-based sample labels")
        ids = (
            array.get_index("component") if "component" in axes else ("series",)
        )
        releases = None
        if "available_at" in array.coords:
            order = ("time", "component") if "component" in axes else ("time",)
            releases = array.coords["available_at"].transpose(*order).values
        return cls(
            array.values,
            dates=array.get_index("time"),
            components=ids,
            axes=axes,
            available_at=releases,
            static=frames.xarray_static(array, ids),
        )

    def to_array(self, *, axes: _Axes = _AXES) -> np.ndarray:
        """Copies values into requested axis order, dropping only singletons."""
        if not isinstance(axes, abc.Sequence):
            raise ValueError("Expected an ordered sequence of axes")
        order = _axes(axes, len(axes))
        absent = [key for key in _AXES if key not in order]
        if any(self.shape[_AXES.index(key)] != 1 for key in absent):
            raise ValueError("Cannot drop a non-singleton axis")
        indices = [_AXES.index(key) for key in (*order, *absent)]
        block = self._values.transpose(indices)
        return block.reshape(block.shape[: len(order)]).copy()

    def to_frame(self, *, multi_index: bool = False) -> pd.DataFrame:
        """Exports long y rows, omitting the sample key for one draw."""
        times, count, draws = self.shape
        frame = pd.DataFrame(
            {
                "unique_id": np.tile(np.repeat(self.components, draws), times),
                "ds": self.dates.repeat(count * draws),
            }
        )
        if draws > 1:
            frame["sample"] = np.tile(np.arange(draws), times * count)
        keys = list(frame)
        frame["y"] = self._values.ravel().copy()
        if self._available is not None:
            frame["available_at"] = self._available.ravel().repeat(draws)
        frames.annotate(frame, self.components, self.static)
        return frame.set_index(keys) if multi_index else frame

    def to_xarray(self) -> Any:
        """Exports a copy as a DataArray including all three coordinates."""
        coords = {
            "time": self.dates.rename("time"),
            "component": list(self.components),
            "sample": np.arange(self.shape[2]),
        }
        if self._available is not None:
            coords["available_at"] = (_AXES[:2], self._available.copy())
        array = _xarray().DataArray(
            self.to_array(), dims=_AXES, coords=coords, name="y"
        )
        return frames.annotate_xarray(array, self.static)

    def to_panel(self, *, freq: str = "D") -> panel.Panel:
        """Checks a regular, single-valued observation grid for fitting."""
        if self.shape[2] != 1:
            raise ValueError("Expected a single value per component and time")
        return panel.prepare(self.to_frame(), freq=freq)

    def to_samples(self, *, origin: Any, model: str) -> pd.DataFrame:
        """Builds forecast rows with a single origin and consecutive leads.

        Values are interpreted as forecasts. Releases and observed targets
        are omitted. Origin must be no later than the first target date.
        """
        if not isinstance(model, str):
            raise ValueError("Expected a model name")
        frame = self.to_frame()
        frame = frame[
            [key for key in ("unique_id", "ds", "sample", "y") if key in frame]
        ]
        frame.attrs.clear()
        frames.annotate(frame, self.components, None)
        frame = frame.rename(columns={"y": "prediction"})
        times, count, draws = self.shape
        if draws == 1:
            frame["sample"] = 0
        frame["origin"] = _timestamps(pd.Series([origin], name="origin")).iloc[
            0
        ]
        frame["model"] = model
        frame["horizon"] = np.repeat(
            np.arange(1, times + 1, dtype=np.int64), count * draws
        )
        scoring.check_times(frame.iloc[::draws], history=False)
        return frame
