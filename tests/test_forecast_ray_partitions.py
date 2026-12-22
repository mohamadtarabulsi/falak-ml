# SPDX-License-Identifier: SUL-1.0
"""Checks worker-side repartitioning and subsequent aligned Ray batches."""

import warnings

import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import ray_pooled
from falak_ml.forecast import ray_stream
from tests import test_forecast_ray_pooled as pooled
from tests import test_forecast_ridge_buffers as cases

pytestmark = pytest.mark.ray
_cluster = pooled._cluster  # pylint: disable=protected-access


def test_repartition(cluster, monkeypatch):
    """Fits from split histories without involving the driver in the shuffle."""
    frames = [cases.observations(uid, "2025-01-01", 20) for uid in "cbade"]
    original = pd.concat(frames).sample(frac=1, random_state=0)
    data = [cluster.put(original.iloc[i::4]) for i in range(4)]
    data.insert(2, pd.DataFrame())
    fetch = cluster.get

    def checked(refs, *args, **kwargs):
        result = fetch(refs, *args, **kwargs)
        assert result is None or isinstance(result, int)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(cluster, "get", checked)
        parts = forecast.partition_ray_series(
            iter(data), partitions=2, max_pending=1
        )
        aligned = parts.align([cluster.put(frames[0].iloc[:2])])

    assert isinstance(parts, forecast.RaySeriesPartitions)
    assert all(isinstance(ref, cluster.ObjectRef) for ref in parts)
    first, second = cluster.get(list(parts))
    assert set(first.unique_id) == {"a", "b", "c"}
    assert set(second.unique_id) == {"d", "e"}
    cases.check(pd.concat([first, second]), original.copy())
    partial, empty = cluster.get(aligned)
    cases.check(partial, frames[0].iloc[:2].copy())
    assert empty.empty
    trained = ray_pooled.fit_ray_ridge(parts, as_of="2025-01-21")
    reference = ray_pooled.fit_ray_ridge(frames, as_of="2025-01-21")
    cases.check(trained.predict(), reference.predict())


def test_align(cluster):
    """Routes sparse updates, split future rows and missing keys to buffers."""
    frames = [cases.observations(uid, "2025-01-01", 21) for uid in "abc"]
    original = pd.concat([frame.iloc[:16] for frame in frames])
    parts = forecast.partition_ray_series(
        [original.iloc[::2], cluster.put(original.iloc[1::2])],
        partitions=10,
    )
    assert len(parts.shards) == len(frames)
    trained = cases.fitted()
    state = ray_stream.start_ray_ridge(parts, fitted=trained)
    updated = state.update(
        parts.align([frames[1].iloc[17:18], frames[1].iloc[16:17]])
    )
    stops = [16, 18, 16]
    future = pd.concat(
        [
            cases.future(frame, stop)
            for frame, stop in zip(frames, stops, strict=True)
        ]
    )
    missing = updated.get_missing_future(parts.align([future.iloc[:1]]), 2)
    cases.check(
        pd.concat(cluster.get(missing)),
        future.iloc[1:][["unique_id", "ds"]].copy(),
    )
    supplied = parts.align([future.iloc[1::2], future.iloc[::2]])
    prediction = updated.predict(horizon=2, future=supplied)
    cases.check(
        pd.concat(cluster.get(prediction)),
        cases.expected(trained, frames, stops),
    )
    with pytest.raises(ValueError, match="Unknown series"):
        parts.align([future.assign(unique_id="unknown")])


def test_integer_ranges(cluster):
    """Normalizes signed and unsigned IDs without lossy numeric promotion."""
    first = pd.DataFrame({"unique_id": [-1], "a": [42]})
    last = pd.DataFrame({"unique_id": [2**64 - 1], "a": [14]})
    parts = forecast.partition_ray_series([first, last, first], partitions=1)
    (merged,) = cluster.get(list(parts))
    assert list(merged.unique_id) == ["-1", str(2**64 - 1), "-1"]
    assert list(merged.a) == [42, 14, 42]
    assert cluster.get(parts.align([pd.DataFrame()]))[0].empty


def test_input_errors(cluster):
    """Rejects malformed schemas and ambiguous identifiers across workers."""
    block = pd.DataFrame({"unique_id": ["1"]})
    bad = [
        ([pd.DataFrame()], "at least one"),
        ([cluster.put(1)], "DataFrame"),
        ([pd.DataFrame({"y": [1]})], "Missing unique_id"),
        ([block, block.assign(x=1)], "same columns"),
        ([block, block.assign(unique_id=1)], "strings or only integers"),
        ([block.assign(unique_id=" ")], "whitespace"),
        ([pd.concat([block, block], axis=1)], "unique columns"),
    ]
    for data, reason in bad:
        with pytest.raises(ValueError, match=reason):
            forecast.partition_ray_series(data, partitions=1)
    with pytest.raises(ValueError, match="partitions"):
        forecast.partition_ray_series([block], partitions=0)
    with pytest.raises(ValueError, match="max_pending"):
        forecast.partition_ray_series([block], partitions=1, max_pending=True)


def test_dataset(cluster):
    """Consumes a real Ray Dataset when the extra data runtime is present."""
    data = pytest.importorskip("ray.data")
    # Ray 2.61 assigns three deprecated fields to its own default context.
    # Check them at construction and keep dataset operations under -Werror.
    with warnings.catch_warnings(record=True) as caught:
        warnings.filterwarnings(
            "always",
            category=DeprecationWarning,
            module=r"^ray\.data\.context$",
        )
        data.DataContext.get_current()
    for warning in caught:
        assert str(warning.message).startswith(
            (
                "`use_push_based_shuffle` is deprecated!",
                "`use_polars` is deprecated,",
                "`use_arrow_tensor_v2` is deprecated.",
            )
        )
    frame = pd.DataFrame({"unique_id": [1, 2, 1, 2], "x": [4, 5, 6, 7]})
    source = data.from_pandas([frame.iloc[:2], frame.iloc[2:]])
    parts = forecast.partition_ray_series(source, partitions=2)
    left, right = cluster.get(list(parts))
    assert list(left.x) == [4, 6]
    assert list(right.x) == [5, 7]
