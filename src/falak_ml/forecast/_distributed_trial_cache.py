# SPDX-License-Identifier: SUL-1.0
"""Compact, per-candidate checkpoints for worker-resident Dask validation."""

import dataclasses
import hashlib
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributed_folds as folds
from falak_ml.forecast import distributed_frame_cv as cv
from falak_ml.forecast import distributed_tuning as cache

# Reuse the exact Dask estimator fingerprints and atomic binary cache format.
# pylint: disable=protected-access


@dataclasses.dataclass(frozen=True)
class Trial:
    """A fixed-size record containing only aggregate validation errors."""

    path: Path
    key: bytes

    def read(self) -> dict | None:
        """Returns a completed trial or skips missing and invalid records."""
        values = cache._read(self.path, self.key, 4)
        if values is None:
            return None
        count, misses, mae, smape = values.tolist()
        if (
            not count.is_integer()
            or not misses.is_integer()
            or not 0 < count <= 2**53
            or not 0 <= misses <= count
            or min(mae, smape) < 0
        ):
            return None
        return {
            "n": int(count),
            "n_misses": int(misses),
            "mae": mae,
            "smape": smape,
        }

    def write(self, row: dict) -> None:
        """Persists only metrics needed for subsequent ranking choices."""
        values = [row[key] for key in ("n", "n_misses", "mae", "smape")]
        cache._write(self.path, self.key, np.asarray(values, dtype=float))


def _fingerprint(
    shard: folds.Shard,
    schedule: dict,
    cutoff: pd.Timestamp,
    interval: int | None,
    max_history: int | None,
) -> str:
    """Hashes visible inputs and eligible outcomes on one worker."""
    digest = hashlib.sha256()
    freq = shard.data.freq
    for index, (origin, stop) in enumerate(schedule.items()):
        train = index == 0 or (interval is not None and index % interval == 0)
        fold = folds.window(shard, origin, stop, max_history, train)
        digest.update(cache._key(b"fold", fold.history, fold.future, freq))
    rows = shard.data._rows
    released = rows.loc[
        (rows["ds"] >= next(iter(schedule))) & (rows["available_at"] < cutoff),
        ["unique_id", "ds", "y", "available_at"],
    ]
    digest.update(cache._key(b"labels", released, None, freq))
    return digest.hexdigest()


def trials(
    directory: Path,
    plan: cv._Plan,
    schedule: dict,
    cutoff: pd.Timestamp,
    interval: int | None,
    max_history: int | None,
) -> dict[str, Trial]:
    """Builds a validation identity without fetching any panel rows."""
    directory.mkdir(parents=True, exist_ok=True)
    client = next(iter(plan.lineup.values())).client
    parts = client.gather(
        [
            client.submit(
                _fingerprint, shard, schedule, cutoff, interval, max_history
            )
            for shard in plan.shards
        ]
    )
    base = cache._encode(
        (
            "frame-validation-v1",
            plan.schema.known,
            plan.schema.static,
            plan.weighted,
            tuple(map(int, plan.requested)),
            cutoff.isoformat(),
            interval,
            None if max_history is None else int(max_history),
            [(o.isoformat(), s.isoformat()) for o, s in schedule.items()],
            parts,
        )
    )
    versions = {name: metadata.version(name) for name in cache._PACKAGES}
    result = {}
    for name, model in plan.lineup.items():
        config = cache._configuration(model, versions)
        key = hashlib.sha256(base + cache._encode(name) + config).digest()
        result[name] = Trial(directory / f"trial-{key.hex()}.bin", key)
    return result
