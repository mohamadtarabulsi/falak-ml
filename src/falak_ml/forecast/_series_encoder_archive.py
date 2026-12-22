# SPDX-License-Identifier: SUL-1.0
"""Store many validated, versioned calendar encoders in one JSON file."""

from collections import abc
import json
from pathlib import Path

from falak_ml.forecast import _limits
from falak_ml.forecast._encoder_archive import (
    _unique,
    _decode,
    encode,
    write_archive,
)
from falak_ml.forecast.encoders import FittedEncoder, _Plan

_FORMAT = "falak-series-encoder-1"
_MAX_BYTES = 32 * 1024 * 1024


def _bounded(payload: bytes) -> bytes:
    """Cap both reads and writes to the same size."""
    if len(payload) > _MAX_BYTES:
        raise _limits.TooLarge("Oversized series encoder archive")
    return payload


def save(path: str | Path, members: abc.Mapping[str, FittedEncoder]) -> None:
    """Write a mapping of ID to complete validated encoder record."""
    # The record includes the same internal feature plan as a single fit.
    # pylint: disable=protected-access
    series = {
        key: json.loads(encode(member, member._plan))
        for key, member in members.items()
    }
    payload = json.dumps(
        {"format": _FORMAT, "series": series}, allow_nan=False
    ).encode("utf-8")
    write_archive(path, _bounded(payload))


def load(path: str | Path) -> dict[str, FittedEncoder]:
    """Reject missing fields or duplicate identifiers at any depth."""
    with Path(path).open("rb") as stream:
        payload = _bounded(stream.read(_MAX_BYTES + 1))
    try:
        record = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique)
    except RecursionError as error:
        raise ValueError("Invalid series encoder archive") from error
    if (
        not isinstance(record, dict)
        or set(record) != {"format", "series"}
        or record["format"] != _FORMAT
        or not isinstance(record["series"], dict)
    ):
        raise ValueError("Invalid series encoder archive")
    return {
        key: FittedEncoder(
            *_decode(json.dumps(item, allow_nan=False).encode(), _Plan)
        )
        for key, item in record["series"].items()
    }
