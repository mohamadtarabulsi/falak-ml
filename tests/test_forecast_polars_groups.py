# SPDX-License-Identifier: SUL-1.0
"""Check multiple overlapping Polars groups against an explicit design."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from falak_ml import forecast
from falak_ml.forecast import lag_transforms as lt

pl = pytest.importorskip("polars")


def _data(start=0, end=24, ids="abcd"):
    return pl.DataFrame(
        [
            {
                "unique_id": name,
                "ds": i,
                "y": float((i * ord(name) + 3) % 11),
                "region": int(name < "c"),
                "channel": int(name in "ac"),
            }
            for name in ids
            for i in range(start, end)
        ]
    )


def _pool(keys, reduction="sum"):
    return forecast.LagGroup({1: [lt.Lag(1)]}, groupby=keys, time_agg=reduction)


def _options(*groups):
    return dict(freq=1, horizon=3, lags=(), group_lag_transforms=groups)


def _design(y):
    return np.stack(
        [
            np.broadcast_to(y.sum(axis=0), y.shape),
            y.reshape(2, 2, -1).mean(axis=1).repeat(2, axis=0),
            np.tile(y.reshape(2, 2, -1).sum(axis=0), (2, 1)),
        ],
        axis=-1,
    )


def _reference(strategy, end):
    y = _data()["y"].to_numpy().reshape(4, -1)
    x = _design(y)
    observed = _data(end=end)["y"].to_numpy().reshape(4, -1)
    forecasts = []
    for lead in range(1, 4):
        step = 1 if strategy == "recursive" else lead
        model = Ridge().fit(x[:, :-step].reshape(-1, 3), y[:, step:].ravel())
        values = model.predict(_design(observed)[:, -1])
        forecasts.append(values)
        if strategy == "recursive":
            observed = np.column_stack((observed, values))
    return np.array(forecasts).T.ravel()


@pytest.mark.parametrize("strategy", ["recursive", "direct"])
def test_crossed_groups(tmp_path, strategy):
    """Use all three reductions for every training and future design row."""
    options = _options(_pool(()), _pool(["region"], "mean"), _pool(["channel"]))
    fitted = forecast.fit_polars(
        _data(), {"ridge": Ridge()}, strategy=strategy, **options
    )
    np.testing.assert_allclose(
        fitted.predict()["prediction"], _reference(strategy, 24)
    )
    path = tmp_path / "groups.falak"
    fitted.save(path)
    replay = forecast.PolarsFitted.load(path)
    replay.update(_data(24, 26))
    np.testing.assert_allclose(
        replay.predict()["prediction"], _reference(strategy, 26)
    )


def test_subset_requires_complete_membership_for_each_group():
    """A complete region may still contain incomplete channels."""
    fitted = forecast.fit_polars(
        _data(),
        {"m": Ridge()},
        **_options(_pool(["region"]), _pool(["channel"])),
    )
    stream = forecast.incremental_polars(fitted)
    with pytest.raises(ValueError, match="complete groups"):
        fitted.subset(["a", "b"])
    with pytest.raises(ValueError, match="complete groups"):
        stream.update(_data(24, 25, "ab"))
    assert fitted.predict().equals(stream.predict())


def test_same_members_different_features(tmp_path):
    """Repeated group keys can advance together through partial updates."""
    options = _options(_pool(["region"]), _pool(["region"], "mean"))
    model = forecast.fit_polars(_data(), {"m": Ridge()}, **options)
    stream = forecast.incremental_polars(model)
    stream.update(_data(24, 25, "ab"))
    path = tmp_path / "parts.falak"
    stream.save(path)
    restored = forecast.IncrementalPolars.load(path)
    assert restored.predict().equals(stream.predict())
    restored.update(_data(24, 25, "cd"))
    model.update(_data(24, 25))
    assert restored.predict().equals(model.predict())


def test_tuning_reads_all_group_labels():
    """Freeze the union of grouping columns before comparing candidates."""
    models = {"regional": Ridge(), "channel": Ridge()}
    tuned = forecast.tune_polars(
        _data().lazy(),
        models,
        freq=1,
        horizon=2,
        windows=2,
        lags=(),
        configurations={
            "regional": {"group_lag_transforms": [_pool(["region"])]},
            "channel": {"group_lag_transforms": [_pool(["channel"])]},
        },
    )
    assert set(tuned.leaderboard["model"]) == set(models)
    assert tuned.fitted.predict().height == 8


@pytest.mark.parametrize(
    "groups, message",
    [
        ([], "nonempty"),
        ([_pool(()), _pool(())], "distinct"),
        ([_pool((), None)], "time_agg"),
        (
            [forecast.LagGroup({1: [lt.Lag(1)]}, partition_by=["region"])],
            "static",
        ),
    ],
)
def test_invalid_groups(groups, message):
    with pytest.raises(ValueError, match=message):
        forecast.fit_polars(_data(), {"m": Ridge()}, **_options(*groups))


def test_ambiguous_shorthand():
    with pytest.raises(ValueError, match="on each LagGroup"):
        forecast.fit_polars(
            _data(), {"m": Ridge()}, groupby=["region"], **_options(_pool(()))
        )
