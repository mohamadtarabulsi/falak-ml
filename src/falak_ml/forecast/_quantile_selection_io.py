# SPDX-License-Identifier: SUL-1.0
"""Checked persistence and replay of out-of-fold quantile comparisons."""

import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile

from falak_ml.forecast import _limits
from falak_ml.forecast import _quantile_selection as selection
from falak_ml.forecast import _quantile_selection_schema as schema
from falak_ml.forecast import _validation
from falak_ml.forecast._predictor_io import _scalar
from falak_ml.forecast.persistence import _unique
from falak_ml.forecast.predictor import Predictor

_MAGIC = b"FALAK-QS\x01"
_HEADER = struct.Struct("<9sI")
_MAX_METADATA = 64 << 20
_MAX_MODEL = 1 << 30
_KEYS = {
    "winner",
    "windows",
    "levels",
    "fallback",
    "average",
    "groups",
    "rows",
    "scores",
}


def _finite(text):
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("Expected finite selection evidence")
    return number


def _metadata(result):
    # pylint: disable=protected-access
    policy = result._policy
    raw = result._rows.loc[:, schema.COLUMNS]
    document = {
        "winner": result.selected_model,
        "windows": result._windows,
        "levels": policy.levels,
        "fallback": policy.fallback,
        "average": policy.average,
        "groups": policy.groups,
        "rows": raw.to_dict("split", index=False)["data"],
        "scores": [
            [name, n, loss, None if math.isnan(wql) else wql]
            for name, n, loss, wql in result.leaderboard.itertuples(
                index=False, name=None
            )
        ],
    }
    payload = json.dumps(
        document, allow_nan=False, separators=(",", ":"), default=_scalar
    ).encode("utf-8")
    if len(payload) > _MAX_METADATA:
        raise _limits.TooLarge("Quantile selection metadata exceeds 64 MiB")
    return payload


def _scores(expected, recorded):
    """Allows small differences in floating-point reductions across hosts."""
    if not isinstance(recorded, list) or len(expected) != len(recorded):
        raise ValueError("Invalid leaderboard length")
    for row, entry in zip(
        expected.itertuples(index=False, name=None), recorded, strict=True
    ):
        if (
            not isinstance(entry, list)
            or len(entry) != 4
            or entry[0] != row[0]
            or _validation.positive(entry[1], "count") != row[1]
        ):
            raise ValueError("Invalid leaderboard entry")
        for value, saved in zip(row[2:], entry[2:], strict=True):
            if math.isnan(value) and saved is None:
                continue
            if not isinstance(saved, float) or not math.isclose(
                value, saved, rel_tol=1e-12
            ):
                raise ValueError("Score disagrees with forecast evidence")


def _replay(predictor, metadata):
    """Recomputes each forecast from earlier errors, then checks the choice."""
    data = json.loads(
        metadata.decode("utf-8"),
        object_pairs_hook=_unique,
        parse_constant=_finite,
        parse_float=_finite,
    )
    if not isinstance(data, dict) or data.keys() != _KEYS:
        raise ValueError("Invalid selection metadata")
    windows = _validation.positive(data["windows"], "windows")
    records = data["rows"]
    levels = _validation.levels(data["levels"])
    if (
        levels is None
        or not isinstance(records, list)
        or len(records) * len(levels) > 2_000_000
        or len(records) * windows > 200_000_000
    ):
        raise ValueError("Invalid or oversized quantile replay")
    winner = data["winner"]
    rows = schema.decode(records)
    # pylint: disable-next=protected-access
    fit, config = predictor._state, predictor._config
    schema.check(fit, rows, config.horizon, winner, windows)
    policy = selection.policy(
        fit.history["unique_id"].unique(),
        data["groups"],
        levels,
        data["fallback"],
        data["average"],
        fit.calibration["origin"].nunique(),
    )
    trial = dataclasses.replace(fit, validation=rows)
    validation = selection.rolling(trial, windows, policy)
    leaderboard = selection.rank_models(
        validation, config.objective.horizon_weight, policy.average
    )
    _scores(leaderboard, data["scores"])
    if winner != leaderboard.at[0, "model"]:
        raise ValueError("Winner disagrees with quantile scores")
    return predictor, winner, leaderboard, validation, policy, rows, windows


def _copy(source, destination, metadata, size):
    """Streams exactly one Predictor archive and checksums the framed data."""
    if not 0 < size <= _MAX_MODEL:
        raise ValueError("Invalid Predictor size")
    digest = hashlib.sha256(_HEADER.pack(_MAGIC, len(metadata)))
    digest.update(metadata)
    while size:
        chunk = source.read(min(size, 1 << 20))
        if not chunk:
            raise ValueError("Truncated Predictor")
        digest.update(chunk)
        destination.write(chunk)
        size -= len(chunk)
    return digest.digest()


def save(result, path: Path) -> None:
    """Validates the current evidence and atomically replaces the file."""
    metadata = _metadata(result)
    replay = _replay(result.predictor, metadata)
    if not replay[3].equals(result.validation):
        raise ValueError("Modified quantile validation forecasts")
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        nested = Path(directory) / "predictor"
        target = Path(directory) / "selection"
        result.predictor.save(nested, data_only=True)
        with target.open("wb") as stream, nested.open("rb") as model:
            stream.write(_HEADER.pack(_MAGIC, len(metadata)))
            stream.write(metadata)
            stream.write(_copy(model, stream, metadata, nested.stat().st_size))
        target.replace(path)


def _unpack(path, nested):
    with path.open("rb") as stream:
        total = os.fstat(stream.fileno()).st_size
        magic, size = _HEADER.unpack(stream.read(_HEADER.size))
        if magic != _MAGIC or not 0 < size <= _MAX_METADATA:
            raise ValueError("Unknown quantile selection format or size")
        count = total - _HEADER.size - size - hashlib.sha256().digest_size
        metadata = stream.read(size)
        with nested.open("wb") as model:
            digest = _copy(stream, model, metadata, count)
        if stream.read(len(digest) + 1) != digest:
            raise ValueError("Selection archive checksum mismatch")
    return metadata


def load(path: Path) -> tuple:
    """Loads only the versioned data format and a native Predictor."""
    try:
        with tempfile.TemporaryDirectory() as directory:
            nested = Path(directory) / "predictor"
            metadata = _unpack(path, nested)
            return _replay(Predictor.load(nested), metadata)
    except (
        AttributeError,
        EOFError,
        IndexError,
        KeyError,
        OverflowError,
        RuntimeError,
        TypeError,
        ValueError,
        ZeroDivisionError,
        struct.error,
    ) as exc:
        raise ValueError(f"Invalid quantile selection archive ({exc})") from exc
