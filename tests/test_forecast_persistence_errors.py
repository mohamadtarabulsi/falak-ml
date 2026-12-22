# SPDX-License-Identifier: SUL-1.0
"""Verify that malformed model files cannot configure arbitrary predictors."""

import hashlib
import json
import math
import struct

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import persistence
from falak_ml.forecast import persistence_schema
from falak_ml.forecast.fitted import fit_regression
from falak_ml.forecast.pooled_lags import lag_regression

_HEADER = struct.Struct("<8sI")


@pytest.fixture(scope="module", name="archive")
def archive_fixture(tmp_path_factory):
    """Produce a valid archive once so damaged copies can override one field."""
    path = tmp_path_factory.mktemp("valid") / "initial.falak"
    data = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2026-01-01", periods=24),
            "y": np.arange(24),
            "kind": "drinks",
        }
    )
    model = lag_regression(expanding=True, statistics=("mean", "std"))
    fitted = fit_regression(data, model, categorical=["kind"])
    persistence.save_regression(fitted, path)
    return path.read_bytes()


@pytest.fixture(name="parts")
def parts_fixture(archive):
    magic, length = _HEADER.unpack_from(archive)
    assert magic == b"FALAKREG"
    end = _HEADER.size + length
    return json.loads(archive[_HEADER.size : end]), bytearray(archive[end:-32])


def _invalid(tmp_path, metadata, data, match="Invalid regression archive"):
    """Recompute the checksum so corruptions reach semantic validation."""
    if isinstance(metadata, dict):
        metadata = json.dumps(metadata).encode("ascii")
    raw = _HEADER.pack(b"FALAKREG", len(metadata)) + metadata + data
    path = tmp_path / "invalid"
    path.write_bytes(raw + hashlib.sha256(raw).digest())
    with pytest.raises(ValueError, match=match):
        persistence.load_regression(path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("version", 2),
        ("version", True),
        ("estimator", "user.module.Run"),
        ("origin_ns", "2025-01-01"),
        ("origin_ns", -(2**63)),
        ("origin_ns", 2**100),
        ("horizon", 0),
        ("horizon", 10**9),
        ("counts", [True]),
        ("counts", [1, 2]),
        ("ids", None),
        ("ids", ["b", "a"]),
        ("ids", []),
        ("reserved", ["a", "a"]),
        ("schema.freq", ""),
        ("schema.freq", 1),
        ("schema.known", ["y"]),
        ("schema.static", ["kind"]),
        ("schema.vocabulary", [["kind", []]]),
        ("schema.vocabulary", [["kind", [1, "2"]]]),
        ("model", []),
        ("model.kind", "third_party"),
        ("model.statistics", ["mean", "invalid"]),
        ("model.offset", 2**60),
        ("model.calendar", False),
    ],
)
def test_reject_invalid_schema(tmp_path, parts, key, value):
    metadata, data = parts
    parent, _, field = key.rpartition(".")
    container = metadata[parent] if parent else metadata
    container[field] = value
    _invalid(tmp_path, metadata, data)


def test_reject_unseen_past(tmp_path, parts):
    metadata, data = parts
    metadata["schema"]["past"] = ["stock"]
    metadata["horizon"] = 3
    _invalid(tmp_path, metadata, data, "recursive horizon")


@pytest.mark.parametrize(
    ("field", "index", "value"),
    [
        ("coef", 0, float("nan")),
        ("last", 0, float("inf")),
        ("deviation", 0, 0),
        ("scale", 0, -1),
        ("center", 0, 1.0),
        ("reference", 0, 1.0),
        ("extra", 0, 0.0),
        ("running", 0, 1.5),
        ("running", 2, -1.0),
    ],
)
def test_reject_corrupt_array(tmp_path, parts, field, index, value):
    metadata, data = parts
    shapes = persistence_schema.parse(metadata).shapes()
    offset = 0
    for key, shape in shapes.items():
        if key == field:
            break
        offset += math.prod(shape)
    np.frombuffer(data, dtype="<f8")[offset + index] = value
    _invalid(tmp_path, metadata, data)


def test_reject_extra_or_incomplete_array(tmp_path, parts):
    metadata, data = parts
    _invalid(tmp_path, metadata, data + b"a", "extra")
    _invalid(tmp_path, metadata, data[:-1], "Insufficient")


def test_check_header_checksum_and_duplicate_fields(tmp_path, archive, parts):
    path = tmp_path / "bad"
    for raw in (b"", b"x" + archive[1:], archive[:-1], archive + b"x"):
        path.write_bytes(raw)
        with pytest.raises(ValueError, match="header|checksum"):
            persistence.load_regression(path)
    metadata, data = parts
    duplicate = b'{"version":1,' + json.dumps(metadata).encode("ascii")[1:]
    _invalid(tmp_path, duplicate, data, "Duplicate")
    _invalid(tmp_path, b'{"version":', data)
