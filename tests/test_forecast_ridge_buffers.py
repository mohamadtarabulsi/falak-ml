# SPDX-License-Identifier: SUL-1.0
"""One-series semantics for worker-resident Ridge state."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast import _ridge_checkpoint as checkpoints
from falak_ml.forecast import _ridge_stream as stream


def observations(uid, start, size):
    """Produces contiguous history with dates specific to the series."""
    dates = pd.date_range(start, periods=size)
    t = np.arange(size)
    return pd.DataFrame(
        {
            "unique_id": uid,
            "ds": dates,
            "y": 4.0 + 0.3 * t + np.sin(t),
            "available_at": dates + pd.Timedelta(10, "h"),
            "known_at": dates - pd.Timedelta(4, "D"),
            "promo": (t % 5 == 0).astype(float),
            "site": 8.0 if uid == "a" else 1.0,
            "rain": 2.0 + np.cos(t),
        }
    )


def fitted(strategy="direct", *, known=True):
    """Trains on a separate, earlier history to exercise transfer."""
    return forecast.fit_regression(
        observations("train", "2024-01-01", 34),
        forecast.regression(
            linear_model.Ridge(), strategy=strategy, scale=True
        ),
        horizon=3,
        static=("site",),
        known=("promo",) if known else (),
        past=("rain",) if strategy != "recursive" else (),
    )


def future(frame, start):
    """Selects the next two known covariates without the withheld targets."""
    return frame.iloc[start : start + 2][
        ["unique_id", "ds", "known_at", "promo"]
    ]


def expected(trained, histories, stops, *, known=True):
    """Runs independent local updates for comparison with remote results."""
    result = []
    for frame, stop in zip(histories, stops, strict=True):
        local = trained.transfer(frame.iloc[:16])
        if stop > 16:
            local.update(frame.iloc[16:stop])
        grid = future(frame, stop) if known else None
        result.append(local.predict(2, future=grid))
    return pd.concat(result, ignore_index=True).assign(model="ridge")


def check(actual, target):
    """Compares all keys, issue dates, unscaled predictions and references."""
    actual, target = (
        frame.sort_values(["unique_id", "ds"], ignore_index=True)
        for frame in (actual, target)
    )
    pd.testing.assert_frame_equal(
        actual[target.columns], target, check_dtype=False
    )


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_snapshot(strategy):
    """Retains only recent lags and preserves fixed-scale recursive state."""
    trained = fitted(strategy)
    data = observations("a", "2025-02-02", 30)
    core = stream.core(trained)
    first = core.start(data.iloc[:16])
    second = core.advance("a", first, data.iloc[16:17])
    third = core.advance("a", second, data.iloc[17:26])
    for state, length in ((third, 26), (first, 16), (second, 17)):
        predictions = core.predict("a", state, 2, future(data, length))
        check(predictions, expected(trained, [data], [length]))
        assert state.context.tail.shape[1] == 7
        assert state.reference.size == 1


def test_invalid_rows():
    """Rejects incomplete, unpublished and revised data without mutation."""
    core = stream.core(fitted())
    data = observations("a", "2025-02-02", 20)
    first = core.start(data.iloc[:16])
    new = data.iloc[16:17]
    for invalid in (
        new.assign(available_at=first.origin + pd.Timedelta(1, "D")),
        new.assign(unique_id="wrong"),
        new.assign(site=2),
        data.iloc[15:16],
        data.iloc[17:18],
        pd.concat([new, new]),
    ):
        with pytest.raises(ValueError):
            core.advance("a", first, invalid)
    withheld = future(data, 16)
    with pytest.raises(ValueError, match="omit y"):
        core.predict("a", first, 2, withheld.assign(y=3))
    with pytest.raises(ValueError, match="known_at"):
        core.predict("a", first, 2, withheld.assign(known_at=first.origin))
    with pytest.raises(ValueError, match="available_at"):
        core.start(data.iloc[:16].assign(available_at=first.origin))
    with pytest.raises(ValueError, match="precede"):
        core.start(observations("x", "2023-02-01", 16))


@pytest.mark.parametrize("expanding", [False, True])
@pytest.mark.parametrize("apply_transform", [False, True])
def test_reload_and_continue(tmp_path, expanding, apply_transform):
    """Restarts from an advanced state with the original, fixed scales."""
    if expanding:
        spec = forecast.lag_regression(
            linear_model.Ridge(),
            expanding=True,
            ewm=0.3,
            scale=True,
            statistics=("mean", "std"),
        )
    else:
        spec = forecast.regression(
            linear_model.Ridge(), strategy="direct", scale=True
        )
    if apply_transform:
        spec = forecast.transform(spec, differences=(1, 3), log1p=True)
    trained = forecast.fit_regression(
        observations("train", "2024-01-01", 34),
        spec,
        horizon=3,
        static=("site",),
        known=("promo",),
    )
    data = observations("a", "2025-01-01", 20)
    core = stream.core(trained)
    advanced = core.advance("a", core.start(data.iloc[:16]), data.iloc[16:17])
    codec = checkpoints.Codec(core, checkpoints.stamp(1))
    record = codec.pack("a", advanced)

    path = tmp_path / "fit"
    forecast.save_regression(trained, path)
    restart = stream.core(forecast.load_regression(path))
    reader = checkpoints.Codec(restart, checkpoints.header(record))
    restored = reader.restore("a", bytearray(record))
    assert restored.origin == advanced.origin
    updated = restart.advance("a", restored, data.iloc[17:18])
    check(
        restart.predict("a", updated, 2, future(data, 18)),
        expected(trained, [data], [18]),
    )


def test_checkpoint_validation():
    """Rejects mismatched fits, missing IDs, damage and swapped keys."""
    core = stream.core(fitted())
    state = core.start(observations("a", "2025-01-01", 16))
    snapshot = checkpoints.stamp(1)
    codec = checkpoints.Codec(core, snapshot)
    record = codec.pack("a", state)
    with pytest.raises(ValueError, match="incompatible"):
        codec.restore("b", record)
    with pytest.raises(ValueError, match="Corrupt"):
        codec.restore("a", record[:-1] + bytes([record[-1] ^ 1]))
    with pytest.raises(ValueError, match="mix"):
        checkpoints.Codec(core, checkpoints.stamp(1)).restore("a", record)
    with pytest.raises(ValueError, match="Incomplete"):
        checkpoints.check_size(snapshot, 0)
    for bad in (None, b"", b"bad!" + record[4:], record[:-1], record * 2):
        with pytest.raises(ValueError):
            codec.restore("a", bad)
    wrong = forecast.fit_regression(
        observations("train", "2024-01-01", 34),
        forecast.regression(
            linear_model.Ridge(alpha=0.2), strategy="direct", scale=True
        ),
        horizon=3,
        static=("site",),
        known=("promo",),
        past=("rain",),
    )
    with pytest.raises(ValueError, match="incompatible"):
        checkpoints.Codec(stream.core(wrong), snapshot).restore("a", record)


def test_log_only_checkpoint():
    """Rejects invalid log inputs and inconsistent original-unit anchors."""
    spec = forecast.regression(
        linear_model.Ridge(), strategy="direct", scale=True
    )
    trained = forecast.fit_regression(
        observations("train", "2024-01-01", 34),
        forecast.transform(spec, log1p=True),
        horizon=3,
    )
    core = stream.core(trained)
    data = observations("a", "2025-01-01", 16)
    state = core.start(data)
    codec = checkpoints.Codec(core, checkpoints.stamp(1))
    restored = codec.restore("a", codec.pack("a", state))
    assert restored.anchors.last == state.anchors.last
    state.anchors.last["a"] += 1
    with pytest.raises(ValueError, match="reference"):
        codec.pack("a", state)
    with pytest.raises(ValueError, match="log"):
        core.start(data.assign(y=-1.0))


@pytest.mark.parametrize(
    "predict", [forecast.predict_spark_ridge, forecast.predict_ray_ridge]
)
def test_validate_callbacks(predict):
    """Checks callable types before starting any worker tasks."""
    for name in ("before_predict", "after_predict"):
        with pytest.raises(TypeError, match=name):
            predict(None, horizon=2, **{name: 42})


def check_callbacks(start, predict, partition, collect):
    """Compares recursive release gaps and streamed predictions to local."""
    trained = forecast.fit_regression(
        observations("train", "2024-01-01", 34),
        forecast.transform(
            forecast.regression(
                linear_model.Ridge(), strategy="recursive", scale=True
            ),
            log1p=True,
            differences=(1,),
        ),
        horizon=3,
    )
    frames = [observations(uid, "2025-01-01", 30) for uid in "ab"]
    frames[0].loc[[25, 27], "available_at"] += pd.Timedelta(1, "D")
    callbacks = dict(
        before_predict=lambda frame: frame * 0.6,
        after_predict=lambda series: series + 0.25,
    )
    data = partition(frames)
    actual = collect(
        predict(
            data, fitted=trained, horizon=2, n_windows=2, step=2, **callbacks
        )
    )
    assert (actual["bridge"] == 1).all()
    scored = []
    for stop in (25, 27):
        local = trained.transfer(pd.concat([f.iloc[:stop] for f in frames]))
        issued = local.predict(3, **callbacks)
        scored.append(issued[issued["horizon"] > 1])
    check(actual, pd.concat(scored)[["unique_id", "ds", "prediction"]])

    local = trained.transfer(pd.concat(frames))
    state = start(data, fitted=trained)
    try:
        check(
            collect(state.predict(horizon=3, **callbacks)),
            local.predict(3, **callbacks),
        )
        check(collect(state.predict(horizon=3)), local.predict(3))
    finally:
        if hasattr(state, "unpersist"):
            state.unpersist(blocking=True)
