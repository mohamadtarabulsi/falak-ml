# SPDX-License-Identifier: SUL-1.0
"""Pairs a numerical model and the exact released histories used on Dask."""

from collections import abc
import dataclasses
import hashlib
import importlib
import json
import os
from pathlib import Path
from typing import Any
import uuid

import pandas as pd

from falak_ml.forecast import _distributed_history as history
from falak_ml.forecast import _distributed_partitions as partitions
from falak_ml.forecast import _distributed_ranks as ranks
from falak_ml.forecast import _distributed_transforms as targets
from falak_ml.forecast import _ragged
from falak_ml.forecast.distributed import (
    FittedDistributed,
    _validate,
    load_distributed,
)
from falak_ml.forecast.distributed_frame import fit_distributed_frame
from falak_ml.forecast.pooled import _dependencies, _Pooled, _workers

# The snapshot checks the portable model's schema and complete series list.
# pylint: disable=protected-access

_FORMAT = "falak-dask-history-v1"
_MODEL = "model.falak"
_MANIFEST = "manifest.json"


def _digest(path: Path) -> str:
    """Computes a streaming checksum without collecting the file in memory."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or invalid snapshot file {path.name}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify(path: Path, digest: str) -> None:
    """Checks a file before parsing it."""
    if _digest(path) != digest:
        raise ValueError(f"Snapshot checksum mismatch for {path.name}")


def _shard(path: Path, index: int) -> Path:
    """Derives names locally, independent of user-supplied identifiers."""
    return path / f"history-{index:06}.parquet"


def _check(
    frame: pd.DataFrame,
    schema: _ragged.Schema,
    ids: tuple[str, ...],
    weight: str | None,
    start: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Validates one complete group, preserving releases across appends."""
    result = partitions.checked(frame, schema, ids, weight, start, None)
    if "available_at" not in result:
        result["available_at"] = result["ds"]
    return result


def _write(
    frame: pd.DataFrame, previous: pd.DataFrame | None, path: Path
) -> str:
    """Writes canonical history once, excluding unused input columns."""
    if previous is not None:
        frame = pd.concat([previous, frame], ignore_index=True)
    # Dask runs this again if it loses a worker, which may still be writing.
    pending = path.with_name(f"{path.stem}-{uuid.uuid4().hex}.tmp")
    try:
        frame.to_parquet(pending, engine="pyarrow", index=False)
        digest = _digest(pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return digest


def _read(path, digest, schema, ids, weight, origin):
    """Checks each group before exposing any rows to the caller."""
    _verify(path, digest)
    source = pd.read_parquet(path, engine="pyarrow")
    frame = _check(source, schema, ids, weight)
    if (
        set(source) != set(frame)
        or history._origin(frame, schema.freq) != origin
    ):
        raise ValueError(
            "Snapshot history disagrees with the model schema or origin"
        )
    return frame


def _types(frame: pd.DataFrame) -> dict:
    """Describes a shard without returning any observations to the driver."""
    return frame.dtypes.to_dict()


@dataclasses.dataclass(frozen=True)
class _Layout:
    """Describes the series assignment shared across snapshot generations."""

    schema: _ragged.Schema
    weight: str | None
    ids: tuple[str, ...]
    origin: pd.Timestamp
    count: int

    def read(self, client, path, digests):
        """Checks all files now, leaving histories resident on workers."""
        groups = partitions.groups(self.ids, self.count)
        jobs = [
            client.submit(
                _read,
                _shard(path, i),
                digest,
                self.schema,
                group,
                self.weight,
                self.origin,
                pure=False,
            )
            for i, (group, digest) in enumerate(
                zip(groups, digests, strict=True)
            )
        ]
        descriptions = client.gather(
            [client.submit(_types, part) for part in jobs]
        )
        meta = {
            key: pd.Series(dtype=dtype)
            for key, dtype in descriptions[0].items()
        }
        dd = importlib.import_module("dask.dataframe")
        with client.as_current():
            return dd.from_delayed(jobs, meta=pd.DataFrame(meta)), jobs

    def save(self, path, fitted, digests):
        """Publishes a complete manifest only after all files are in place."""
        base = targets.inner(fitted._local)
        if (
            fitted.origin != self.origin
            or self.ids != base._ids
            or base._schema != self.schema
        ):
            raise ValueError("Fitted model disagrees with snapshot histories")
        fitted.save(path / _MODEL, data_only=True)
        manifest = {
            "format": _FORMAT,
            "origin": self.origin.isoformat(),
            "ids": self.ids,
            "weight": self.weight,
            "model": _digest(path / _MODEL),
            "shards": digests,
        }
        pending = path / "manifest.tmp"
        pending.write_text(json.dumps(manifest), encoding="utf-8")
        pending.replace(path / _MANIFEST)


def _prepare(
    data, client, schema, weight, as_of, path, *, count, previous=None
):
    """Shuffles once to check complete series before writing any files."""
    workers = _workers(client, _dependencies()[0])
    count = count or workers
    expected = start = None
    if previous is not None:
        expected, start = previous._layout.ids, previous._layout.origin
    path.mkdir(parents=True, exist_ok=False)
    ids, parts = partitions.partition(data, client, count, expected)
    groups = partitions.groups(ids, count)
    jobs = [
        client.submit(_check, part, schema, group, weight, start, pure=False)
        for part, group in zip(parts, groups, strict=True)
    ]
    origin = history._common(
        client.gather(
            [client.submit(history._origin, part, schema.freq) for part in jobs]
        ),
        as_of,
    )
    layout = _Layout(schema, weight, ids, origin, len(groups))
    prior = [None] * layout.count
    if previous is not None:
        _, prior = previous._layout.read(
            client, previous._path, previous._digests
        )
    digests = client.gather(
        [
            client.submit(_write, part, old, _shard(path, i), pure=False)
            for i, (part, old) in enumerate(zip(jobs, prior, strict=True))
        ]
    )
    # The next fit needs every worker, also one that stopped while it wrote.
    ranks.restored(client, workers)
    return layout.read(client, path, digests)[0], layout, digests


@dataclasses.dataclass(frozen=True)
class DistributedSnapshot:
    """A verified pair of portable fitted state and worker histories.

    Attributes:
        fitted: Forecaster for local or worker prediction.
        history: Dask DataFrame of the normalized observations and releases.
    """

    fitted: FittedDistributed
    history: Any
    _path: Path
    _layout: _Layout
    _digests: tuple[str, ...]
    _model_digest: str

    def update(
        self,
        new_data: Any,
        *,
        path: str | os.PathLike[str],
        as_of: str | pd.Timestamp | None = None,
    ) -> FittedDistributed:
        """Saves a fresh snapshot with updated lags and unchanged trees.

        Supply contiguous Dask rows from the saved origin for all series,
        including the original covariates and weights. Use a new directory.
        Returns the new forecaster. The original snapshot remains unchanged.
        """
        return self._append(new_data, None, path, as_of, replay=False)

    def refresh(
        self,
        new_data: Any,
        model: _Pooled,
        *,
        path: str | os.PathLike[str],
        as_of: str | pd.Timestamp | None = None,
    ) -> FittedDistributed:
        """Fits extra trees on arrivals and saves the full updated history.

        Use the same arguments as resume. Only the new observations serve
        as labels. Earlier observations provide lag and transform state.
        Returns the new forecaster. The original snapshot remains unchanged.
        """
        _validate(model)
        return self._append(new_data, model, path, as_of, replay=False)

    def resume(
        self,
        new_data: Any,
        model: _Pooled,
        *,
        path: str | os.PathLike[str],
        as_of: str | pd.Timestamp | None = None,
    ) -> FittedDistributed:
        """Adds trees on the entire history and publishes a fresh snapshot.

        Args:
            new_data: Contiguous Dask observations for every ID from the
                saved origin. Include the same covariates and weight column.
            model: Compatible distributed model with additional boosting rounds.
            path: New directory on shared storage.
            as_of: Optional expected origin after appending observations.

        Returns:
            The new model. The original snapshot remains unchanged.
        """
        _validate(model)
        return self._append(new_data, model, path, as_of, replay=True)

    def _append(self, new_data, model, path, as_of, *, replay):
        """Branches from the verified files even after in-memory updates."""
        client = self.fitted._client if model is None else model.client
        checkpoint = self._path / _MODEL
        _verify(checkpoint, self._model_digest)
        fitted = load_distributed(checkpoint, client=client)
        target = Path(path).absolute()
        data, layout, digests = _prepare(
            new_data,
            client,
            self._layout.schema,
            self._layout.weight,
            as_of,
            target,
            count=self._layout.count,
            previous=self,
        )
        if not replay:
            data = data[data.ds >= self._layout.origin]
        if model is None:
            fitted.update_dask(data, as_of=layout.origin)
        else:
            extend = fitted.resume_dask if replay else fitted.refresh_dask
            fitted = extend(
                data, model, sample_weight=layout.weight, as_of=layout.origin
            )
        layout.save(target, fitted, digests)
        return fitted


def fit_distributed_snapshot(
    data: Any,
    model: _Pooled,
    *,
    path: str | os.PathLike[str],
    freq: str = "D",
    known: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    horizon: int | abc.Sequence[int] = 1,
    sample_weight: str | None = None,
    as_of: str | pd.Timestamp | None = None,
) -> FittedDistributed:
    """Fits from worker-written Parquet and publishes the model beside it.

    Args:
        data: Dask DataFrame of released observations ending together.
        model: A distributed_model with an active synchronous client.
        path: New directory shared by all workers and the driver.
        freq: Pandas calendar frequency.
        known: Numeric covariates available at known_at.
        static: Numeric attributes fixed and known before each series begins.
        horizon: Forecast length or increasing direct leads.
        sample_weight: Optional observation weight column.
        as_of: Optional required first date after the history.

    Returns:
        Portable fitted state. Load the directory to access the saved history.
    """
    _validate(model)
    target = Path(path).absolute()
    schema = _ragged.Schema(
        freq, _ragged.names(known), _ragged.names(static), (), ()
    )
    frame, layout, digests = _prepare(
        data,
        model.client,
        schema,
        sample_weight,
        as_of,
        target,
        count=model.partitions,
    )
    fitted = fit_distributed_frame(
        frame,
        model,
        freq=freq,
        known=schema.known,
        static=schema.static,
        horizon=horizon,
        sample_weight=sample_weight,
        as_of=layout.origin,
    )
    layout.save(target, fitted, digests)
    return fitted


def load_distributed_snapshot(
    path: str | os.PathLike[str], *, client: Any
) -> DistributedSnapshot:
    """Verifies a trusted snapshot and restores history on a new Dask client.

    Args:
        path: Completed snapshot directory on a shared filesystem.
        client: Active synchronous Dask client.

    Returns:
        A fitted forecaster and a Dask DataFrame of released training rows.
    """
    directory = Path(path).absolute()
    manifest = directory / _MANIFEST
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError(
            "Incomplete snapshot. Open a model file with load_distributed"
        )
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("format") != _FORMAT:
        raise ValueError("Unexpected snapshot format")
    _verify(directory / _MODEL, record.get("model"))
    fitted = load_distributed(directory / _MODEL, client=client)
    base = targets.inner(fitted._local)
    digests = record.get("shards")
    if (
        record.get("ids") != list(base._ids)
        or record.get("origin") != fitted.origin.isoformat()
        or not isinstance(digests, list)
        or not 1 <= len(digests) <= len(base._ids)
        or "weight" not in record
    ):
        raise ValueError("Snapshot manifest disagrees with the fitted model")
    layout = _Layout(
        base._schema, record["weight"], base._ids, fitted.origin, len(digests)
    )
    frame, _ = layout.read(client, directory, digests)
    return DistributedSnapshot(
        fitted, frame, directory, layout, tuple(digests), record["model"]
    )
