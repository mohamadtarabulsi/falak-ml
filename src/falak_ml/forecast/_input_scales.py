# SPDX-License-Identifier: SUL-1.0
"""Measures dated inputs against each series' own usual level."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _ragged

_SUFFIX = "_vs_usual"
# Estimator settings that refer to features by position.
_POSITIONAL = ("cst", "constraint", "transformers", "categorical_feature")
# Until 1.6 the default of scikit-learn was called warn.
_AUTOMATIC = ("", "auto", "from_dtype", "warn")
_MARGIN = 1.5
Option = bool | tuple[str, ...] | None


def option(value: Any) -> Option:
    """Accepts a switch, a list of input names or no preference."""
    if value is None or isinstance(value, bool):
        return value
    names = _ragged.names(value)
    if any(not isinstance(name, str) for name in names) or len(
        set(names)
    ) != len(names):
        raise ValueError("scale_inputs must be a boolean or distinct names")
    return names


def enable(model):
    """Turns scaling on for a recipe whose author left the choice open."""
    if model.scale_inputs is not None or not model.scale:
        return model
    for key, value in model.estimator.get_params().items():
        if value is None or isinstance(value, str) and value in _AUTOMATIC:
            continue
        if any(word in key for word in _POSITIONAL):
            return model
    return dataclasses.replace(model, scale_inputs=True)


def refuse(model) -> None:
    """Stops distributed training, which never holds a whole series."""
    if model.scale_inputs:
        raise ValueError(
            "Distributed training does not support scale_inputs. Fit with "
            "Predictor or fit_regression, or scale the columns yourself"
        )


def _spread(values: pd.core.groupby.DataFrameGroupBy) -> np.ndarray:
    """Returns deviations, with an exact zero for inputs that never move."""
    spread = values.std(ddof=0).to_numpy()
    return np.where(values.max() == values.min(), 0.0, spread)


@dataclasses.dataclass(frozen=True)
class Scales:
    """Holds the usual level and spread of each input in every series.

    An input that barely moved in training can jump later and look a hundred
    times more unusual than anything the model saw. Copies stop at _MARGIN
    times the training extremes, and the original column keeps the full value.
    """

    names: tuple[str, ...]
    ids: pd.Index = dataclasses.field(compare=False)
    center: np.ndarray = dataclasses.field(compare=False)
    spread: np.ndarray = dataclasses.field(compare=False)
    typical: np.ndarray = dataclasses.field(compare=False)
    low: np.ndarray = dataclasses.field(compare=False)
    high: np.ndarray = dataclasses.field(compare=False)

    @classmethod
    def measure(cls, frame: pd.DataFrame, names: tuple[str, ...]) -> "Scales":
        """Learns from training rows, which precede the forecast origin."""
        values = frame.groupby("unique_id")[list(names)]
        spread = _spread(values)
        moving = np.where(spread > 0, spread, np.nan)
        typical = np.ones(len(names))
        used = np.isfinite(moving).any(axis=0)
        typical[used] = np.nanmedian(moving[:, used], axis=0)
        spread = np.where(spread > 0, spread, typical)
        center = values.mean()
        with np.errstate(over="ignore", invalid="ignore"):
            low = ((values.min() - center) / spread).min().to_numpy()
            high = ((values.max() - center) / spread).max().to_numpy()
        if not np.isfinite([low, high]).all():
            raise ValueError("Expected finite scaled inputs")
        return cls(
            names,
            center.index,
            center.to_numpy(),
            spread,
            typical,
            _MARGIN * low,
            _MARGIN * high,
        )

    def cover(self, frame: pd.DataFrame) -> "Scales":
        """Adds new series and keeps the levels of those already fitted."""
        rows = frame.loc[~frame["unique_id"].isin(self.ids)]
        if rows.empty:
            return self
        values = rows.groupby("unique_id")[list(self.names)]
        spread = _spread(values)
        center = values.mean()
        return dataclasses.replace(
            self,
            ids=self.ids.append(center.index),
            center=np.concatenate((self.center, center)),
            spread=np.concatenate(
                (self.spread, np.where(spread > 0, spread, self.typical))
            ),
        )

    def rows(self, ids: abc.Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
        """Looks up the level and spread for each requested series."""
        index = self.ids.get_indexer(ids)
        return self.center[index], self.spread[index]

    def copy(
        self, name: str, ids: abc.Iterable[str], values: np.ndarray
    ) -> np.ndarray:
        """Expresses one input in units of each series' own spread."""
        index = self.names.index(name)
        center, spread = self.rows(ids)
        scaled = (values - center[:, index]) / spread[:, index]
        return np.clip(scaled, self.low[index], self.high[index])

    def extend(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Adds the copies. Tables of future inputs have no past columns."""
        ids = frame["unique_id"]
        return frame.assign(
            **{
                column(name): self.copy(name, ids, frame[name].to_numpy(float))
                for name in self.names
                if name in frame
            }
        )


def column(name: str) -> str:
    """Names the scaled copy of an input."""
    return name + _SUFFIX


@dataclasses.dataclass(frozen=True)
class Scaled(_ragged.Schema):
    """Checks the supplied columns, then adds their scaled copies."""

    source: _ragged.Schema = dataclasses.field(kw_only=True)
    scales: Scales = dataclasses.field(kw_only=True)

    def history(self, data):
        """Accepts the original columns, including those of new series."""
        return extend(self, self.source.history(data))

    def future(self, data, expected, origin, leads=()):
        """Applies the fitted levels to inputs for upcoming dates."""
        frame = self.source.future(data, expected, origin, leads)
        return self.scales.extend(frame)


def schema(source: _ragged.Schema, scales: Scales) -> Scaled:
    """Declares each scaled copy in the same role as its original."""

    def copies(names):
        return names + tuple(column(n) for n in names if n in scales.names)

    return Scaled(
        source.freq,
        copies(source.known),
        source.static,
        copies(source.past),
        source.vocabulary,
        tuple((lead, copies(names)) for lead, names in source.known_by_horizon),
        source=source,
        scales=scales,
    )


def planned(fields: _ragged.Schema, plan) -> _ragged.Schema:
    """Changes which inputs each lead can see, along with their copies."""
    source = dataclasses.replace(supplied(fields), known_by_horizon=plan)
    return like(fields, source)


def like(fields: _ragged.Schema, source: _ragged.Schema) -> _ragged.Schema:
    """Gives another schema for the same columns the same scaled copies."""
    if not isinstance(fields, Scaled):
        return source
    return schema(source, fields.scales)


def covering(fields: _ragged.Schema, frame: pd.DataFrame) -> _ragged.Schema:
    """Remembers the levels of new series for their future inputs."""
    if not isinstance(fields, Scaled):
        return fields
    return dataclasses.replace(fields, scales=fields.scales.cover(frame))


def extend(fields: _ragged.Schema, frame: pd.DataFrame) -> pd.DataFrame:
    """Adds any scaled copies to rows that were checked separately."""
    if not isinstance(fields, Scaled):
        return frame
    return fields.scales.cover(frame).extend(frame)


def supplied(fields: _ragged.Schema) -> _ragged.Schema:
    """Returns the roles of the columns that a user provides."""
    return fields.source if isinstance(fields, Scaled) else fields


def choose(
    model, frame: pd.DataFrame, fields: _ragged.Schema
) -> tuple[str, ...]:
    """Finds inputs whose usual level or spread depends on the series.

    Flags with two values and inputs that all series share gain nothing from
    a second column, and one series has nothing to be compared with.
    """
    inputs = fields.known + fields.past
    if not model.scale_inputs:
        return ()
    if model.scale_inputs is not True:
        missing = set(model.scale_inputs).difference(inputs)
        if missing:
            raise ValueError(
                f"scale_inputs needs known or past columns: {sorted(missing)}"
            )
        return model.scale_inputs
    if not inputs or frame["unique_id"].nunique() < 2:
        return ()
    scales = Scales.measure(frame, inputs)
    values = np.stack((scales.center, scales.spread))
    varied = (np.ptp(values, axis=1) > 1e-9 * scales.typical).any(axis=0)
    return tuple(
        name
        for name, needed in zip(inputs, varied, strict=True)
        if needed
        and frame[name].nunique() > 2
        and (frame.groupby("unique_id")[name].nunique() > 1).any()
        and column(name) not in frame
    )


def prepare(
    model, frame: pd.DataFrame, fields: _ragged.Schema
) -> tuple[pd.DataFrame, _ragged.Schema]:
    """Adds scaled copies to training rows and to the fitted schema."""
    names = choose(model, frame, fields)
    if not names:
        return frame, fields
    scales = Scales.measure(frame, names)
    return scales.extend(frame), schema(fields, scales)


def selected(fields: _ragged.Schema) -> tuple[str, ...]:
    """Lists the inputs that have a scaled copy."""
    return fields.scales.names if isinstance(fields, Scaled) else ()
