# SPDX-License-Identifier: SUL-1.0
"""Exercises reusable distributed training designs on real Ray workers."""

import pandas as pd
import pytest

from falak_ml.forecast import ray_pooled
from tests import test_forecast_ray_pooled as pooled
from tests import test_forecast_ridge_preprocessing as reference

pytestmark = pytest.mark.ray
_cluster = pooled._cluster  # pylint: disable=protected-access


@pytest.mark.parametrize("strategy, features", reference.DESIGNS)
def test_reuse(cluster, strategy, features, tmp_path, monkeypatch):
    """Retains shards and fits multiple models without further worker reads."""
    parts, local, options = reference.inputs(strategy, features)
    shards = (cluster.put(frame) for frame in parts + [pd.DataFrame()])
    with ray_pooled.preprocess_ray_ridge(
        shards, max_pending=2, **options
    ) as cache:
        frames = cluster.get(cache.to_shards())
        assert len(frames) == len(parts) + 1
        assert frames[-1].empty
        rows = pd.concat(frames[:-1], ignore_index=True)
        with monkeypatch.context() as patch:
            patch.setattr(cluster, "get", lambda *_: pytest.fail("worker read"))
            reference.compare(cache, rows, local, parts, tmp_path)
    with pytest.raises(ValueError, match="closed"):
        cache.to_shards()


def test_invalid_shard(cluster):
    """Rejects a held back observation before any model can be fitted."""
    parts, _, options = reference.inputs("direct")
    late = parts[1].assign(available_at="2026-04-02")
    with pytest.raises(ValueError, match="Shard 1"):
        ray_pooled.preprocess_ray_ridge(
            [parts[0], cluster.put(late)], **options
        )


def test_worker_lags(cluster, tmp_path):
    """Fresh and frozen lag models run entirely on Ray shards."""

    def fit(parts, **kwargs):
        return ray_pooled.fit_ray_ridge(
            [cluster.put(p) for p in parts], **kwargs
        )

    def predict(parts, **kwargs):
        refs = ray_pooled.predict_ray_ridge(
            [cluster.put(p) for p in parts], **kwargs
        )
        return pd.concat(cluster.get(refs), ignore_index=True)

    reference.check_workers(fit, predict, tmp_path)
