# SPDX-License-Identifier: SUL-1.0
"""Incremental Ridge forecasts on a local two-worker Ray cluster."""

import pandas as pd
import pytest

from falak_ml.forecast import ray_pooled
from falak_ml.forecast import ray_stream
from falak_ml.forecast import worker_regression
from tests import test_forecast_ray_pooled as pooled
from tests import test_forecast_ridge_buffers as cases
from tests import test_forecast_worker_regression as trees

pytestmark = pytest.mark.ray
_cluster = pooled._cluster  # pylint: disable=protected-access


def test_steps(cluster):
    """Advances one shard and compares both snapshots to local forecasts."""
    histories = [
        cases.observations("a", "2025-01-01", 20),
        cases.observations("b", "2025-02-10", 20),
    ]
    trained = cases.fitted()
    histories_at_start = [cluster.put(f.iloc[:16]) for f in histories]
    state = ray_stream.start_ray_ridge(
        histories_at_start, fitted=trained, max_pending=1
    )
    new = state.update([cluster.put(histories[0].iloc[16:18]), pd.DataFrame()])
    with pytest.raises(ValueError, match="wrong update shard"):
        state.update([histories[1].iloc[16:18], pd.DataFrame()])
    with pytest.raises(ValueError, match="only one shard"):
        ray_stream.start_ray_ridge(histories_at_start * 2, fitted=trained)

    for snapshot, stops in ((new, [18, 16]), (state, [16, 16])):
        grid = [
            cases.future(f, i) for f, i in zip(histories, stops, strict=True)
        ]
        refs = snapshot.predict(horizon=2, future=grid)
        assert all(isinstance(r, cluster.ObjectRef) for r in refs)
        cases.check(
            pd.concat(cluster.get(refs)),
            cases.expected(trained, histories, stops),
        )
    grids = cluster.get(new.make_future_dataframe(2))
    for part, frame, stop in zip(grids, histories, (18, 16), strict=True):
        cases.check(part, cases.future(frame, stop)[["unique_id", "ds"]].copy())
    first, second = cluster.get(new.make_future_dataframe(2, ids=["b"]))
    assert first.empty and list(first) == list(second)
    cases.check(second, grids[1])
    missing = cluster.get(
        new.get_missing_future([grids[0].head(1), cluster.put(grids[1])], 2)
    )
    cases.check(missing[0], grids[0].tail(1).copy())
    assert missing[1].empty
    with pytest.raises(ValueError, match="More than one row"):
        duplicate = pd.concat([grids[0], grids[0]])
        cluster.get(new.get_missing_future([duplicate, grids[1]], 2))
    with pytest.raises(ValueError, match="Unexpected"):
        cluster.get(new.get_missing_future(grids[::-1], 2))

    with pytest.raises(ValueError, match="horizon"):
        new.make_future_dataframe(0)
    selected, other = cluster.get(
        new.predict(
            horizon=2,
            ids=["a"],
            future=[cases.future(histories[0], 18), pd.DataFrame()],
        )
    )
    assert other.empty and list(other) == list(selected)
    cases.check(selected, cases.expected(trained, histories[:1], [18]))
    with pytest.raises(ValueError, match="Unknown series ID"):
        state.predict(horizon=2, ids=["x"], future=grid)
    with pytest.raises(ValueError, match="distinct"):
        state.predict(horizon=2, ids=["a", "a"], future=grid)
    with pytest.raises(ValueError, match="every series"):
        cluster.get(state.predict(horizon=2, ids=["a"], future=grid))
    with pytest.raises(ValueError, match="known_at"):
        cluster.get(
            state.predict(
                horizon=2,
                future=[grid[0].assign(known_at="2026-01-01"), grid[1]],
            )
        )


def test_rolling(cluster):
    """Uses a single shard containing two independent series without knowns."""
    trained = cases.fitted("recursive", known=False)
    frames = [cases.observations(uid, "2025-03-21", 21) for uid in "ab"]
    first = ray_stream.start_ray_ridge(
        [pd.concat([f.iloc[:16] for f in frames])], fitted=trained
    )
    next_day = first.update([frames[1].iloc[16:17]])
    latest = next_day.update([frames[1].iloc[17:19]])
    cases.check(
        cluster.get(latest.predict(horizon=2, ids=["b"]))[0],
        cases.expected(trained, frames[1:], [19], known=False),
    )
    cases.check(
        cluster.get(latest.predict(horizon=2))[0],
        cases.expected(trained, frames, [16, 19], known=False),
    )


def test_checkpoint(cluster):
    """Resumes independent lags and verifies the full distributed manifest."""
    trained = cases.fitted("recursive", known=False)
    frames = [cases.observations(uid, "2025-03-21", 21) for uid in "ab"]
    state = ray_stream.start_ray_ridge(
        [f.iloc[:16] for f in frames], fitted=trained
    )
    updated = state.update([pd.DataFrame(), frames[1].iloc[16:17]])
    refs = updated.checkpoint()
    assert all(isinstance(ref, cluster.ObjectRef) for ref in refs)
    resumed = ray_stream.start_ray_ridge(refs, fitted=trained, resume=True)
    latest = resumed.update([pd.DataFrame(), frames[1].iloc[17:19]])
    cases.check(
        pd.concat(cluster.get(latest.predict(horizon=2))),
        cases.expected(trained, frames, [16, 19], known=False),
    )
    with pytest.raises(ValueError, match="Incomplete"):
        ray_stream.start_ray_ridge(refs[:1], fitted=trained, resume=True)
    with pytest.raises(ValueError, match="mix"):
        ray_stream.start_ray_ridge(
            [refs[0], state.checkpoint()[1]], fitted=trained, resume=True
        )
    with pytest.raises(ValueError, match="Duplicate"):
        frame = cluster.get(refs[0])
        ray_stream.start_ray_ridge(
            [pd.concat([frame, frame])], fitted=trained, resume=True
        )


def test_callbacks(cluster):
    """Runs recursive callbacks on separate shards and restored histories."""
    cases.check_callbacks(
        ray_stream.start_ray_ridge,
        ray_pooled.predict_ray_ridge,
        lambda frames: [cluster.put(frame) for frame in frames],
        lambda refs: pd.concat(cluster.get(refs), ignore_index=True),
    )


def test_regression(cluster):
    """Scores and advances a portable forest on worker histories."""
    trees.check_remote(
        ray_stream.start_ray_regression,
        worker_regression.predict_ray_regression,
        lambda frames: [cluster.put(frame) for frame in frames],
        lambda refs: pd.concat(cluster.get(refs), ignore_index=True),
    )
