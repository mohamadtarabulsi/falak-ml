# SPDX-License-Identifier: SUL-1.0
"""Portable, data-only archives for fitted panel forecasters."""

import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from typing import Any

import numpy as np
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.forecast import _booster_archive
from falak_ml.forecast import _booster_tables
from falak_ml.forecast import _forest_pack
from falak_ml.forecast import _global_design
from falak_ml.forecast import _input_scales_io as input_scales
from falak_ml.forecast import _limits
from falak_ml.forecast import _sklearn_archive
from falak_ml.forecast import _target_change
from falak_ml.forecast import _transform_archive
from falak_ml.forecast import _tree_tables
from falak_ml.forecast import objects
from falak_ml.forecast import persistence_schema
from falak_ml.forecast._transformed_regression import (
    TransformedRegression,
)
from falak_ml.forecast.fitted import FittedRegression

_Fitted = FittedRegression | TransformedRegression

_MAGIC = b"FALAKREG"
_HEADER = struct.Struct("<8sI")
_DIGEST_SIZE = hashlib.sha256().digest_size
_MAX_HEADER = 16 * 1024**2
_MAX_DATA = 512 * 1024**2
_LINEAR = (
    linear_model.Ridge,
    linear_model.LinearRegression,
    linear_model.Lasso,
    linear_model.ElasticNet,
    linear_model.HuberRegressor,
)


@dataclasses.dataclass(frozen=True)
class _Linear:
    """Evaluates a standardized linear map with no estimator dependencies."""

    mean: np.ndarray
    deviation: np.ndarray
    coef: np.ndarray
    intercept: float

    def predict(self, design: np.ndarray) -> np.ndarray:
        """Maintains the original subtraction, division and prediction order."""
        return (
            (design - self.mean) / self.deviation
        ) @ self.coef + self.intercept


def linear_steps(estimator: Any) -> tuple[Any, Any]:
    """Validate affine archive support for fitted and unfitted estimators."""
    scaler = None
    # Subclasses can override prediction and preprocessing behavior.
    # pylint: disable=unidiomatic-typecheck
    if type(estimator) is pipeline.Pipeline and len(estimator.steps) == 2:
        scaler, estimator = estimator[0], estimator[1]
        if type(scaler) is not preprocessing.StandardScaler:
            raise ValueError("Only StandardScaler preprocessing can be saved")
    if type(estimator) not in _LINEAR:
        raise ValueError(
            "Unsupported estimator. Use Ridge, LinearRegression, Lasso, "
            "ElasticNet, HuberRegressor, KNeighborsRegressor, SVR, "
            "RandomForestRegressor, ExtraTreesRegressor or "
            "LGBMRegressor."
        )
    return scaler, estimator


def _linear(estimator: Any) -> _Linear:
    """Extracts only fitted affine transforms with known inference semantics."""
    if isinstance(estimator, _Linear):
        return estimator
    scaler, estimator = linear_steps(estimator)
    coef = estimator.coef_
    mean, deviation = np.zeros_like(coef), np.ones_like(coef)
    if scaler is not None:
        if scaler.with_mean:
            mean = scaler.mean_
        if scaler.with_std:
            deviation = scaler.scale_
    return _Linear(mean, deviation, coef, estimator.intercept_)


def _nodes(
    forests: tuple[_tree_tables.Forest, ...], description: dict
) -> dict[str, np.ndarray]:
    """Joins the trees of all estimators and packs those of a forest."""
    nodes = np.concatenate([forest.nodes for forest in forests])
    if forests[0].average:
        packed = _forest_pack.pack(nodes, forests[0].width)
        if packed is not None:
            description["splits"] = len(packed["thresholds"])
            return packed
    return {"nodes": nodes}


def _arrays(
    fitted: FittedRegression, description: dict
) -> dict[str, np.ndarray]:
    """Collects bounded context and one set of weights per fitted estimator."""
    # pylint: disable=protected-access
    arrays = dict(vars(fitted._context), reference=fitted._reference)
    arrays |= input_scales.arrays(fitted._schema, fitted._ids)
    info = _sklearn_archive.describe(fitted._model.estimator)
    if info is not None:
        description.update(version=4, learner=info, sizes=[])
        if info["name"] != "HuberRegressor":
            return dict(
                arrays,
                **_sklearn_archive.capture(fitted._estimators, description),
            )
    recipe = _booster_archive.describe(fitted._model.estimator)
    if recipe is None:
        forests = tuple(_tree_tables.convert(e) for e in fitted._estimators)
    else:
        description["booster"] = recipe
        forests = tuple(
            _booster_tables.convert(e, recipe["family"])
            for e in fitted._estimators
        )
    if all(f is not None for f in forests):
        if len({f.average for f in forests}) != 1:
            raise ValueError("Cannot mix averaging and additive trees")
        description.update(
            version=2 if recipe is None else 3,
            tree_sizes=[len(f.nodes) for f in forests],
            average=forests[0].average,
        )
        return dict(
            arrays,
            **_nodes(forests, description),
            intercept=np.asarray([f.intercept for f in forests]),
        )
    weights = [_linear(item) for item in fitted._estimators]
    for key in ("mean", "deviation", "coef", "intercept"):
        arrays[key] = np.asarray([getattr(w, key) for w in weights])
    return arrays


def _restore(
    layout: persistence_schema.Layout, arrays: dict[str, np.ndarray]
) -> FittedRegression:
    """Reconstructs only local classes from validated parameters."""
    layout.validate(arrays)
    if layout.sizes:
        weights = _sklearn_archive.predictors(
            layout.model.estimator, layout.sizes, arrays
        )
    elif layout.tree_sizes:
        nodes = (
            arrays["nodes"]
            if layout.splits is None
            else _forest_pack.unpack(arrays)
        )
        blocks = np.split(nodes, np.cumsum(layout.tree_sizes)[:-1])
        weights = tuple(
            _tree_tables.Forest(
                nodes, intercept, layout.width, layout.average, layout.engine
            )
            for nodes, intercept in zip(
                blocks, arrays["intercept"], strict=True
            )
        )
    else:
        weights = tuple(
            _Linear(*row)
            for row in zip(
                arrays["mean"],
                arrays["deviation"],
                arrays["coef"],
                arrays["intercept"],
                strict=True,
            )
        )
    context = _global_design.Context(
        arrays["center"],
        arrays["scale"],
        arrays["tail"],
        arrays["last"],
        arrays["extra"],
        arrays["running"],
    )
    fitted = FittedRegression(
        layout.model,
        input_scales.restore(layout.schema, layout.ids, arrays),
        layout.ids,
        layout.leads,
        weights,
        layout.counts,
        context,
        layout.origin,
        arrays["reference"],
        layout.reserved,
    )
    if layout.changes:
        return _target_change.restore(fitted, *layout.changes)
    return fitted


def _number(value: Any) -> int | float:
    """Converts numeric category and parameter scalars to JSON values."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise ValueError("Unsupported non-numeric parameter")


def _unique(pairs: list[tuple[str, Any]]) -> dict:
    """Rejects ambiguous metadata with duplicate object fields."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate regression archive field")
    return result


def _read(path: Path) -> tuple[bytes, bytes]:
    """Verifies framing, allocation limits and checksum before parsing JSON."""
    with path.open("rb") as stream:
        total = os.fstat(stream.fileno()).st_size
        header = stream.read(_HEADER.size)
        if len(header) != _HEADER.size:
            raise ValueError("Truncated regression archive header")
        magic, size = _HEADER.unpack(header)
        count = total - _HEADER.size - size - _DIGEST_SIZE
        if magic != _MAGIC or size > _MAX_HEADER or not 0 <= count <= _MAX_DATA:
            raise ValueError("Invalid regression archive header or size")
        metadata, payload = stream.read(size), stream.read(count)
        digest = hashlib.sha256(header)
        digest.update(metadata)
        digest.update(payload)
        if stream.read(_DIGEST_SIZE + 1) != digest.digest():
            raise ValueError("Regression archive checksum mismatch")
    return metadata, payload


def _unpack(
    layout: persistence_schema.Layout, data: bytes
) -> dict[str, np.ndarray]:
    """Infers sizes from metadata without accepting a dtype or shape."""
    offset = 0
    arrays = {}
    for name, shape in layout.shapes().items():
        count = math.prod(shape)
        dtype = layout.dtype(name)
        end = offset + count * dtype.itemsize
        if end > len(data):
            raise ValueError(f"Insufficient regression archive data for {name}")
        values = np.frombuffer(data, dtype, count=count, offset=offset)
        native = dtype.newbyteorder("=")
        arrays[name] = values.reshape(shape).astype(native, copy=True)
        offset = end
    if offset != len(data):
        raise ValueError("Unexpected extra regression archive data")
    return arrays


def _manifest(data: dict) -> tuple[persistence_schema.Layout, dict | None]:
    """Separates the optional transformation from the original layout."""
    transform = None
    if isinstance(data, dict) and "transform" in data:
        transform = data.pop("transform")
        if not isinstance(transform, dict):
            raise ValueError("Invalid target transform")
    return persistence_schema.parse(data), transform


def _write(
    fitted: _Fitted, inner: FittedRegression, path: str | os.PathLike[str]
) -> None:
    """Writes metadata, arrays and a checksum before replacing path."""
    description = persistence_schema.describe(inner)
    inner = _target_change.strip(inner)
    if isinstance(fitted, TransformedRegression):
        description["transform"] = _transform_archive.describe(fitted)
    arrays = _arrays(inner, description)
    metadata = json.dumps(
        description,
        allow_nan=False,
        default=_number,
        separators=(",", ":"),
    ).encode("ascii")
    if len(metadata) > _MAX_HEADER:
        raise _limits.TooLarge("Regression metadata exceeds the 16 MiB limit")
    layout, transform = _manifest(json.loads(metadata))
    layout.validate(arrays)
    if transform is not None:
        _transform_archive.restore(transform, inner)
    size = sum(a.size * layout.dtype(key).itemsize for key, a in arrays.items())
    if size > _MAX_DATA:
        raise _limits.TooLarge("Regression data exceeds the 512 MiB limit")
    path = Path(path)
    header = _HEADER.pack(_MAGIC, len(metadata))
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with stream:
            digest = hashlib.sha256()
            for chunk in (header, metadata):
                stream.write(chunk)
                digest.update(chunk)
            for key in layout.shapes():
                block = np.ascontiguousarray(
                    arrays[key], dtype=layout.dtype(key)
                )
                stream.write(block)
                digest.update(block)
            stream.write(digest.digest())
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


@objects.writes
def save_regression(
    fitted: _Fitted, path: str | os.PathLike[str], *, data_only: bool = False
) -> None:
    """Saves a fitted forecaster for prediction, updates and transfer.

    Estimators and transforms listed in docs/persistence.md are stored as
    numbers and settings. Any other model, such as your own class, goes into
    an object file that needs load_regression(path, trusted=True).

    Args:
        fitted: A regression from fit_regression with any estimator.
        path: Single file to create or replace in an existing directory.
        data_only: Raise an error instead of storing Python objects.

    Raises:
        TypeError: If fitted is not a fitted regression.
        ValueError: If data_only is set for a model that needs an object file.
        OSError: If writing or replacing the file fails.
    """
    # pylint: disable=protected-access
    inner = (
        fitted._inner if isinstance(fitted, TransformedRegression) else fitted
    )
    if not isinstance(inner, FittedRegression):
        raise TypeError("Expected a FittedRegression")
    with objects.fallback(fitted, path, data_only):
        _write(fitted, inner, path)


@objects.reads
def load_regression(
    path: str | os.PathLike[str],
    *,
    trusted: bool = False,
    sha256: str | None = None,
) -> _Fitted:
    """Restores a fitted forecaster from save_regression.

    Args:
        path: A single file produced by save_regression.
        trusted: Confirms that you trust the source of a file with Python
            objects, which can run code when opened.

    Returns:
        A forecaster with fixed weights or trees, independent lag state
        and any fitted target transformations.

    Raises:
        ValueError: For malformed, damaged or unsupported archives, or
            Python objects without trusted=True.
        OSError: If reading the file fails.
    """
    if objects.stored(path):
        return objects.restored(path, _Fitted, trusted)
    metadata, payload = _read(Path(path))
    try:
        data = json.loads(metadata.decode("ascii"), object_pairs_hook=_unique)
        layout, transform = _manifest(data)
        inner = _restore(layout, _unpack(layout, payload))
        if transform is not None:
            return _transform_archive.restore(transform, inner)
        return inner
    except (
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        RecursionError,
    ) as error:
        raise ValueError(f"Invalid regression archive: {error}") from error
