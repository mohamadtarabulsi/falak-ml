# SPDX-License-Identifier: SUL-1.0
"""Reversible transforms of labeled observations and joint sample paths."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _frequencies
from falak_ml.forecast._component_ops import _positions
from falak_ml.forecast._pipeline_ops import PanelStep
from falak_ml.forecast.components import Components
from falak_ml.forecast.joint import _draws
from falak_ml.forecast.panel import _calendar, _series_ids, _timestamps


@dataclasses.dataclass(frozen=True)
class _Block:
    """A private working copy with explicit release times for each cell."""

    values: np.ndarray
    releases: np.ndarray
    positions: dict[str, int]

    @classmethod
    def read(cls, source, freq, names):
        """Resolves labels once and fills only implicit release times."""
        if not isinstance(source, Components):
            raise ValueError("Expected Components")
        if not set(names).issubset(source.components):
            raise ValueError("Missing selected component labels")
        table = source.available_at
        if table is None:
            dates = source.dates
            grid = _calendar(dates[0], len(dates) + 1, freq)
            if not grid[:-1].equals(dates):
                raise ValueError(
                    "Provide available_at or regular dates at freq"
                )
            ends = grid[1:] - pd.Timedelta(1, unit="ns")
            releases = np.broadcast_to(
                ends.to_numpy()[:, None], source.shape[:2]
            ).copy()
        else:
            releases = table.to_numpy(dtype="datetime64[ns]", copy=True)
        positions = {key: i for i, key in enumerate(source.components)}
        return cls(source.to_array(), releases, positions)

    def rows(self, names, cutoff=None):
        """Stacks each date's draws in order, aligning columns by name."""
        indices = [self.positions[key] for key in names]
        released = self.releases[:, indices]
        keep = slice(None)
        if cutoff is not None:
            keep = (released < cutoff).all(axis=1)
        # Select dates before handing any values to a user-supplied estimator.
        cube = self.values[:, indices, :][keep]
        matrix = cube.transpose(0, 2, 1).reshape(-1, len(indices))
        return matrix, released[keep], indices


def _convert(method, rows):
    """Requires a finite dense result for the same ordered sample grid."""
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            converted = method(rows.copy())
    except FloatingPointError as error:
        raise ValueError("Invalid numeric transform result") from error
    return _arrays.numeric(converted, rows.shape, "transform result")


def _waiting(releases, joint):
    """Holds mixed columns back until the last of them is released."""
    if not joint:
        return releases
    return np.broadcast_to(releases.max(-1, keepdims=True), releases.shape)


@dataclasses.dataclass(frozen=True)
class _Group:
    """One fitted estimator with the latest input timestamp of each column."""

    names: tuple[str, ...]
    estimator: Any = dataclasses.field(repr=False)
    n_samples: int
    fitted_at: np.ndarray
    joint: bool

    @classmethod
    def fit(cls, names, step, blocks, cutoff, joint):
        """Pools released draws across histories without padding the grids."""
        matrices, latest = [], []
        for block in blocks:
            rows, releases, _ = block.rows(names, cutoff)
            if len(rows):
                matrices.append(rows)
                latest.append(releases.max(axis=0))
        if not matrices:
            raise ValueError(f"No released training rows for {names}")
        training = np.concatenate(matrices)
        estimator = step.build()
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                estimator.fit(training.copy())
        except FloatingPointError as error:
            raise ValueError("Invalid numeric transform fit") from error
        scaled = _convert(estimator.transform, training)
        restored = _convert(estimator.inverse_transform, scaled)
        # A fixed absolute tolerance could silently erase a small-unit series.
        tolerance = np.max(np.abs(training), axis=0) * 1e-10
        if not np.allclose(restored, training, rtol=1e-8, atol=tolerance):
            raise ValueError("Transform failed to invert the training values")
        fitted_at = _waiting(np.max(latest, axis=0), joint)
        return cls(names, estimator, len(training), fitted_at, joint)

    def apply(self, block, inverse):
        """Updates just this group's values and their information times."""
        rows, releases, indices = block.rows(self.names)
        method = (
            self.estimator.inverse_transform
            if inverse
            else self.estimator.transform
        )
        n_dates, _, n_draws = block.values.shape
        cube = _convert(method, rows).reshape(n_dates, n_draws, len(indices))
        block.values[:, indices, :] = cube.transpose(0, 2, 1)
        releases = _waiting(releases, self.joint)
        block.releases[:, indices] = np.maximum(releases, self.fitted_at)


def _separate(names, transformer, blocks, cutoff):
    """Lists the names to fit in one call without changing any scale.

    The built-in scales compute every column by itself. Columns with the same
    released rows can therefore share a matrix. A custom estimator may do
    anything with its columns, so it sees one at a time.
    """
    if not isinstance(transformer, str):
        return [(name,) for name in names]
    groups = {}
    for name in names:
        released = [
            (block.releases[:, block.positions[name]] < cutoff).tobytes()
            for block in blocks
        ]
        groups.setdefault(tuple(released), []).append(name)
    return [tuple(group) for group in groups.values()]


@dataclasses.dataclass(frozen=True)
class ComponentTransform:
    """Fitted transformation of named components, reusable on new paths.

    Attributes:
        origin: Exclusive publication cutoff of the training rows.
        freq: Calendar assumed for values without explicit release times.
        components: Selected labels in the requested order.
    """

    origin: pd.Timestamp
    freq: str
    components: tuple[str, ...]
    _groups: tuple[_Group, ...] = dataclasses.field(repr=False)

    def summary(self) -> pd.DataFrame:
        """Returns training draw counts and last release by label."""
        rows = {
            name: (name, group.n_samples, fitted_at)
            for group in self._groups
            for name, fitted_at in zip(
                group.names, group.fitted_at, strict=True
            )
        }
        return pd.DataFrame(
            [rows[name] for name in self.components],
            columns=["unique_id", "n_samples", "fitted_at"],
        )

    def _apply(self, data, *, inverse):
        block = _Block.read(data, self.freq, self.components)
        for group in self._groups:
            group.apply(block, inverse)
        return Components(
            block.values,
            dates=data.dates,
            components=data.components,
            available_at=block.releases,
            static=data.static,
        )

    def transform(self, data: Components) -> Components:
        """Applies the frozen fit to observations or sample paths by label."""
        return self._apply(data, inverse=False)

    def inverse_transform(self, data: Components) -> Components:
        """Restores original units, retaining conservative release times."""
        return self._apply(data, inverse=True)

    def inverse_samples(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Restores aligned path forecasts without losing sample identities.

        Args:
            frame: Aligned sample forecasts in transformed units. Any
                reference and actual columns must also be transformed.

        Returns:
            A copy in original units and row order. Jointly transformed
            actuals retain the latest contributing release at each date.

        Raises:
            ValueError: Incompatible paths or forecast before the fit cutoff.
        """
        _draws(frame)
        if (frame["origin"] < self.origin).any():
            raise ValueError("Forecast origin precedes transform fit cutoff")
        rows = frame.reset_index(drop=True)
        rows["unique_id"] = _series_ids(rows)
        ordered = rows.sort_values(
            ["unique_id", "model", "origin", "horizon", "sample"]
        )
        labels = ordered["unique_id"].unique()
        positions = ordered.index.to_numpy().reshape(len(labels), -1).T
        if not set(self.components).issubset(labels):
            raise ValueError("Missing selected component labels")
        columns = {
            key: frame[key].to_numpy(dtype=float, copy=True)
            for key in ("prediction", "reference", "actual")
            if key in frame
        }
        if "actual" in columns:
            releases = frame["available_at"].to_numpy(copy=True)
        for group in self._groups:
            indices = positions[:, pd.Index(labels).get_indexer(group.names)]
            for values in columns.values():
                values[indices] = _convert(
                    group.estimator.inverse_transform, values[indices]
                )
            if "actual" in columns:
                releases[indices] = _waiting(releases[indices], group.joint)
        result = frame.copy()
        for key, values in columns.items():
            result[key] = values
        if "actual" in columns:
            result["available_at"] = releases
        return result


def _histories(data):
    """Normalizes the two forms without iterating over component axes."""
    if isinstance(data, Components):
        return (data,)
    if (
        not isinstance(data, abc.Sequence)
        or not data
        or not all(isinstance(item, Components) for item in data)
    ):
        raise ValueError("Expected Components or a nonempty sequence of them")
    return tuple(data)


def fit_component_transform(
    data: Components | abc.Sequence[Components],
    *,
    origin: Any,
    transformer: Any = "standard",
    components: abc.Sequence[str | int] | None = None,
    joint: bool = False,
    freq: str = "D",
    power: float | None = None,
) -> ComponentTransform:
    """Fits a reversible transformation using only pre-origin releases.

    Args:
        data: One history or histories pooled by component label. Each
            eligible date and sample pair has equal weight.
        origin: Exclusive publication cutoff in UTC.
        transformer: Standard, robust, minmax or boxcox (lowercase), or a
            cloneable, invertible estimator whose fitted methods transform
            rows independently and preserve the input matrix dimensions.
        components: Ordered subset to change. By default all histories
            must have identical label sets and all labels are selected.
        joint: Fit all selected columns together using complete released
            rows. Otherwise each selected label uses its own release mask.
        freq: UTC period frequency where available_at is absent. Implicit
            releases fall one nanosecond before the following period.
        power: Fixed Box-Cox exponent. Omit to estimate from training rows.

    Returns:
        A frozen fit. Output cells never predate the latest release used
        to fit or compute them.

    Raises:
        ValueError: Invalid inputs, no eligible data, or invalid transform.
    """
    histories = _histories(data)
    if not isinstance(joint, bool):
        raise ValueError("joint must be boolean")
    if not isinstance(freq, str) or not freq.strip():
        raise ValueError("freq must be a pandas frequency string")
    if _frequencies.rule(freq).n <= 0:
        raise ValueError("Expected a positive frequency")
    cutoff = _timestamps(pd.Series([origin], name="origin")).iat[0]
    labels = histories[0].components
    if components is None:
        selected = labels
        if any(set(item.components) != set(labels) for item in histories[1:]):
            raise ValueError("Specify components for different label sets")
    else:
        selected = tuple(labels[i] for i in _positions(labels, components))
    step = PanelStep(transformer, power=power)
    blocks = [_Block.read(item, freq, selected) for item in histories]
    limit = cutoff.to_datetime64()
    groups = [selected]
    if not joint:
        groups = _separate(selected, transformer, blocks, limit)
    fitted = tuple(
        _Group.fit(names, step, blocks, limit, joint) for names in groups
    )
    return ComponentTransform(cutoff, freq, selected, fitted)
