# SPDX-License-Identifier: SUL-1.0
"""Crossed totals, releases, sample order and safe hierarchy archives."""

import hashlib
import json
import struct

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import ComponentHierarchy, Components


def _crossed():
    """Creates two crossed dimensions with cancelling leaf variation."""
    values = np.random.default_rng(29).integers(0, 100, (13, 4, 19))
    values[:, 1] = 100 - values[:, 0]
    dates = pd.date_range("2020", periods=13)
    releases = np.column_stack(
        [dates + np.timedelta64(i, "ns") for i in (1, 3, 0, 2)]
    )
    bottom = Components(
        values,
        dates=dates,
        components=list("abcd"),
        available_at=releases,
        static=pd.DataFrame({"unit": ["kg"] * 4}, index=list("abcd")),
    )
    parents = {
        "a": ["east", "store"],
        "b": ["east", "web"],
        "c": ["west", "store"],
        "d": ["west", "web"],
        **{k: "all" for k in ("east", "west", "store", "web")},
    }
    totals = pd.DataFrame(
        {"unit": ["kg"] * 5},
        index=["all", "web", "east", "store", "west"],
    )
    return ComponentHierarchy(
        bottom, parents, total_static=totals, metadata={"window": [1, "年"]}
    )


def _small():
    """Creates a simple pair without release times or additional attributes."""
    return Components(
        [[1, 2], [3, 4]],
        components=["a", "b"],
        dates=pd.date_range("2024", periods=2),
    )


def test_crossed_rollup_counts_each_leaf_once():
    hierarchy = _crossed()
    assert hierarchy.top == "all"
    assert hierarchy.groups["store"] == ("a", "c")
    assert hierarchy.groups["all"] == hierarchy.bottom.components
    expected = np.vstack(
        [
            np.eye(4),
            [1, 1, 0, 0],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 1],
            [1, 1, 1, 1],
        ]
    )
    matrix = hierarchy.summation_matrix()
    paths = hierarchy.rollup()
    assert tuple(matrix.index) == paths.components
    assert tuple(matrix.columns) == hierarchy.bottom.components
    np.testing.assert_array_equal(matrix, expected)
    np.testing.assert_array_equal(
        paths.to_array(), expected @ hierarchy.bottom.to_array()
    )
    np.testing.assert_array_equal(paths.to_array()[:, 4], 100)
    releases = paths.available_at
    np.testing.assert_array_equal(releases["store"], releases["a"])
    np.testing.assert_array_equal(releases["west"], releases["d"])
    np.testing.assert_array_equal(releases["all"], releases["b"])
    assert paths.static["unit"].tolist() == ["kg"] * 9


def test_slice_roundtrip_preserves_static_and_draws(tmp_path):
    hierarchy = _crossed()
    path = tmp_path / "regions.fvc"
    hierarchy.select(start="2020-01-04", end="2020-01-09", samples=[3, 1]).save(
        path
    )
    restored = ComponentHierarchy.load(path)
    expected = hierarchy.rollup().select(
        start="2020-01-04", end="2020-01-09", samples=[3, 1]
    )
    assert restored.metadata == hierarchy.metadata
    assert restored.parents == hierarchy.parents
    result = restored.rollup()
    assert result.shape == (6, 9, 2)
    np.testing.assert_array_equal(result.to_array(), expected.to_array())
    pd.testing.assert_frame_equal(result.available_at, expected.available_at)
    pd.testing.assert_frame_equal(result.static, expected.static)
    with pytest.raises(ValueError, match="archive"):
        Components.load(path)


def test_copies_graph_and_nested_metadata(tmp_path):
    parents = {"a": ["all"], "b": "all"}
    metadata = {"values": [False, 2.5, None, {"field": 1}]}
    hierarchy = ComponentHierarchy(_small(), parents, metadata=metadata)
    parents["a"].clear()
    metadata.clear()
    hierarchy.parents.clear()
    hierarchy.metadata["values"].clear()
    path = tmp_path / "sales.fvc"
    hierarchy.save(path)
    restored = ComponentHierarchy.load(path)
    assert restored.metadata["values"] == [False, 2.5, None, {"field": 1}]
    assert restored.parents == {"a": ("all",), "b": ("all",)}
    assert restored.rollup().available_at is None
    np.testing.assert_array_equal(restored.rollup().to_array()[:, 2, 0], [3, 7])


@pytest.mark.parametrize(
    ("edges", "message"),
    [
        ({}, "mapping"),
        ({"a": "top", "b": []}, "ordered"),
        ({"a": " top ", "b": "top"}, "printable"),
        ({"a": ["top", "top"], "b": "top"}, "Repeated"),
        ({"a": "top", "b": "base"}, "one top"),
        ({"a": "top"}, "leaves"),
        ({"a": "top", "b": "top", "x": "y", "y": "x"}, "Cycle"),
        ({"a": "top", "b": "x", "x": ["y", "top"], "y": "x"}, "Cycle"),
    ],
)
def test_reject_invalid_graph(edges, message):
    with pytest.raises(ValueError, match=message):
        ComponentHierarchy(_small(), edges)


@pytest.mark.parametrize(
    "metadata", [[1], {3: "str"}, {"a": float("nan")}, {"a": (3,)}]
)
def test_reject_lossy_metadata(metadata):
    with pytest.raises(ValueError, match="metadata"):
        ComponentHierarchy(
            _small(), {"a": "all", "b": "all"}, metadata=metadata
        )


def test_deep_graph_and_recursive_metadata():
    parents = {"a": "0", "b": "0", **{str(i): str(i + 1) for i in range(1500)}}
    hierarchy = ComponentHierarchy(_small(), parents)
    assert hierarchy.groups["1500"] == ("a", "b")
    loop = {}
    loop["ref"] = loop
    with pytest.raises(ValueError, match="nesting"):
        ComponentHierarchy(_small(), parents, metadata=loop)


def test_missing_static_and_overflow():
    full = _crossed()
    with pytest.raises(ValueError, match="Static fields"):
        ComponentHierarchy(full.bottom, full.parents)
    with pytest.raises(ValueError, match="Static fields"):
        ComponentHierarchy(
            full.bottom,
            full.parents,
            total_static=pd.DataFrame(
                {"unit": [0] * 5}, index=list(full.groups)
            ),
        )
    large = Components(
        [[1e308, 1e308]], components=["a", "b"], dates=["2024-01-01"]
    )
    with pytest.raises(ValueError, match="Nonfinite"):
        ComponentHierarchy(large, {"a": "all", "b": "all"}).rollup()


def test_recheck_tampered_or_foreign_archive(tmp_path):
    path = tmp_path / "corrupt"
    _small().save(path)
    with pytest.raises(ValueError, match="hierarchy archive"):
        ComponentHierarchy.load(path)
    _crossed().save(path)
    raw = path.read_bytes()
    path.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="checksum"):
        ComponentHierarchy.load(path)
    magic, count = struct.unpack("<8sI", raw[:12])
    header = json.loads(raw[12 : 12 + count])
    header["hierarchy"]["totals"].reverse()
    data = json.dumps(header).encode("ascii")
    payload = (
        struct.pack("<8sI", magic, len(data)) + data + raw[12 + count : -32]
    )
    path.write_bytes(payload + hashlib.sha256(payload).digest())
    with pytest.raises(ValueError, match="total order"):
        ComponentHierarchy.load(path)
