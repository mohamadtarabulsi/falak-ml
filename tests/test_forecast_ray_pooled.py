# SPDX-License-Identifier: SUL-1.0
"""Checks pooled Ridge training and leakage guards on two Ray workers."""

import os
import time

import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast import ray_pooled

pytestmark = pytest.mark.ray


@pytest.fixture(scope="module", name="cluster")
def _cluster():
    """Uses two independent workers on an isolated local Ray runtime."""
    ray = pytest.importorskip("ray")
    if ray.is_initialized():
        pytest.skip("Requires an isolated local Ray runtime")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RAY_USAGE_STATS_ENABLED", "0")
        ray.init(
            address="local",
            num_cpus=2,
            include_dashboard=False,
            object_store_memory=128 * 1024**2,
        )
        try:
            yield ray
        finally:
            ray.shutdown()


def _frame(i):
    """Makes a complete series with delays in both targets and promotions."""
    day = pd.date_range("2026-03-01", periods=31)[i:]
    return pd.DataFrame(
        {
            "unique_id": f"0{i}",
            "ds": day,
            "y": i**2 + day.day * i % 19 + day.day / 2,
            "available_at": day
            + pd.to_timedelta((day.day == 18).astype(int), unit="D"),
            "promo": (day.day + i) % 4,
            "known_at": day.where(day.day == 23, day - pd.Timedelta(7, "D")),
            "stores": i + 3,
            "sales": (day.day * i) % 11,
            "weight": 0.0 if i == 3 else 2 + day.day / 5,
        }
    ).sample(frac=1, random_state=i)


def test_worker_resident(cluster, tmp_path, monkeypatch):
    """Observes real concurrent reduction on two different worker PIDs."""
    summarize = ray_pooled._summarize  # pylint: disable=protected-access

    def traced(*args):
        (tmp_path / str(os.getpid())).touch()
        deadline = time.monotonic() + 30
        while len(list(tmp_path.iterdir())) < 2:
            if time.monotonic() > deadline:
                raise RuntimeError("Expected two Ray workers")
            time.sleep(0.05)
        return summarize(*args)

    monkeypatch.setattr(ray_pooled, "_summarize", traced)
    shards = [cluster.put(_frame(i)) for i in (1, 2, 3)]
    fetch = cluster.get

    def checked(ref, *args, **kwargs):
        assert ref not in shards
        return fetch(ref, *args, **kwargs)

    monkeypatch.setattr(cluster, "get", checked)
    fit = ray_pooled.fit_ray_ridge(shards, as_of="2026-04-01")
    assert len(fit.predict()) == 3
    pids = {int(path.name) for path in tmp_path.iterdir()}
    assert os.getpid() not in pids
    assert len(pids) >= 2


@pytest.mark.parametrize("strategy", ["recursive", "stacked", "direct"])
def test_pooled_matches_local(cluster, strategy, tmp_path):
    """Checks reduction, ordering, weights, portability and resumed updates."""
    parts = [_frame(i) for i in (4, 1, 3, 2, 5, 6)]
    frame = pd.concat(parts, ignore_index=True)
    args = dict(
        known=("promo",),
        static=("stores",),
        horizon=3,
        sample_weight="weight",
        past=() if strategy == "recursive" else ("sales",),
    )
    options = dict(strategy=strategy, scale=strategy != "direct")
    local = forecast.fit_regression(
        frame,
        forecast.regression(
            linear_model.Ridge(alpha=0.45, solver="svd"), **options
        ),
        **args,
    )
    parts.extend([pd.DataFrame(), _frame(7).iloc[:0]])
    shards = (
        cluster.put(part) if i % 2 else part for i, part in enumerate(parts)
    )
    pooled = ray_pooled.fit_ray_ridge(
        shards, as_of="2026-04-01", alpha=0.45, max_pending=3, **args, **options
    )
    assert pooled.training_rows == local.training_rows
    assert pooled.feature_names == local.feature_names
    future = local.make_future_dataframe().assign(
        promo=1, known_at="2026-03-31"
    )
    pd.testing.assert_frame_equal(
        pooled.predict(future=future),
        local.predict(future=future),
        atol=1e-9,
        rtol=1e-9,
    )
    path = tmp_path / "ridge.falak"
    forecast.save_regression(pooled, path)
    restored = forecast.load_regression(path)
    panel = pd.concat([frame, future], ignore_index=True)
    refs = ray_pooled.predict_ray_ridge([panel], horizon=3, fitted=restored)
    actual = cluster.get(refs[0])
    expected = local.predict(future=future)
    pd.testing.assert_frame_equal(
        actual[expected.columns], expected, atol=1e-9, rtol=1e-9
    )
    update = frame.loc[frame.ds == "2026-03-31"].assign(
        ds="2026-04-01", available_at="2026-04-01"
    )
    updated = local.update(update)
    future = updated.make_future_dataframe().assign(
        promo=2, known_at="2026-04-01"
    )
    pd.testing.assert_frame_equal(
        restored.update(update).predict(future=future),
        updated.predict(future=future),
        rtol=1e-9,
        atol=1e-9,
    )


def test_unavailable_promotion(cluster):
    """Changing a covariate unknown at its origin cannot move the fit."""
    frame = _frame(1)
    other = cluster.put(_frame(2))
    modified = frame.copy()
    modified.loc[modified.ds == "2026-03-23", "promo"] = 1e7
    args = dict(
        known=("promo",), as_of="2026-04-01", strategy="direct", horizon=2
    )
    first = ray_pooled.fit_ray_ridge([other, frame], **args)
    second = ray_pooled.fit_ray_ridge([modified, other], max_pending=1, **args)
    future = first.make_future_dataframe().assign(
        promo=4, known_at="2026-03-31"
    )
    pd.testing.assert_frame_equal(
        first.predict(future=future),
        second.predict(future=future),
        atol=1e-10,
        rtol=1e-10,
    )


@pytest.mark.parametrize("column", ["known_at", "available_at"])
def test_unreleased_shard(cluster, column):
    frame = _frame(1)
    frame.loc[0, column] = pd.Timestamp("2026-04-01")
    with pytest.raises(ValueError, match=column):
        ray_pooled.fit_ray_ridge(
            [_frame(2), cluster.put(frame)],
            known=("promo",),
            as_of="2026-04-01",
        )


def test_bad_shards(cluster):
    """Refuses split histories, missing releases and malformed references."""
    ref = cluster.put(_frame(1))
    fit = ray_pooled.fit_ray_ridge
    origin = "2026-04-01"
    with pytest.raises(ValueError, match="Duplicate.*partition_ray_series"):
        fit([ref, ref], as_of=origin)
    with pytest.raises(ValueError, match="available_at"):
        fit([ref, _frame(2).drop(columns="available_at")], as_of=origin)
    with pytest.raises(ValueError, match="Shard 1.*DataFrame"):
        fit([ref, cluster.put(3)], as_of=origin)
    expected = "as_of=2026-04-03.*last row of 01 is 2026-04-01"
    with pytest.raises(ValueError, match=expected):
        fit([ref], as_of="2026-04-03")
    with pytest.raises(TypeError, match="iterable"):
        fit(_frame(1), as_of=origin)
    with pytest.raises(ValueError, match="positive sample_weight"):
        fit([_frame(3)], as_of=origin, sample_weight="weight")
    with pytest.raises(ValueError, match="max_pending"):
        fit([ref], as_of=origin, max_pending=0)
    for empty in ([], [pd.DataFrame()]):
        with pytest.raises(ValueError, match="at least one Ray history"):
            fit(empty, as_of=origin)
    assert cluster.is_initialized()


def _sort(frame):
    return frame.sort_values(["unique_id", "origin", "ds"], ignore_index=True)


def test_pooled_windows(cluster, monkeypatch):
    """One late series delays every shard without exposing any held-out data."""
    shards = [
        _frame(i).loc[lambda f: f.ds.dt.day >= 4].copy() for i in (1, 2, 3)
    ]
    shards[0].loc[shards[0].ds.dt.day == 28, "available_at"] = pd.Timestamp(
        "2026-04-02"
    )
    options = dict(
        horizon=2,
        step=1,
        max_history=20,
        known=("promo",),
        sample_weight="weight",
        static=("stores",),
        past=("sales",),
    )
    local = forecast.regression_backtest(
        pd.concat(shards, ignore_index=True),
        {
            "ridge": forecast.regression(
                linear_model.Ridge(alpha=0.5, solver="svd"), strategy="stacked"
            )
        },
        windows=2,
        level=None,
        **options,
    ).predictions
    fetch = cluster.get
    received = []

    def checked(ref, *args, **kwargs):
        result = fetch(ref, *args, **kwargs)
        received.append(result)
        return result

    def predict():
        return ray_pooled.predict_ray_ridge(
            [cluster.put(shard) for shard in shards],
            alpha=0.5,
            n_windows=2,
            strategy="stacked",
            max_pending=2,
            **options,
        )

    monkeypatch.setattr(cluster, "get", checked)
    refs = predict()
    assert len(received) == 2
    assert not received[0].ids
    assert isinstance(received[1], tuple)
    assert all(isinstance(ref, cluster.ObjectRef) for ref in refs)
    actual = _sort(pd.concat(fetch(refs)))
    pd.testing.assert_frame_equal(actual, _sort(local))
    assert set(actual["n_train"]) == {20}
    assert set(actual["bridge"]) == {1, 2}
    for shard in shards:
        shard.loc[shard.ds.dt.day >= 28, "y"] = 99999
    changed = _sort(pd.concat(fetch(predict())))
    assert not actual.actual.equals(changed.actual)
    pd.testing.assert_series_equal(actual.prediction, changed.prediction)


def test_live_covariates(cluster):
    """Scores a future suffix on workers, including empty input partitions."""
    parts = [_frame(i).loc[lambda f: f.ds.dt.day >= 4].copy() for i in (1, 2)]
    for part in parts:
        part.loc[part.ds.dt.day > 29, "y"] = float("nan")
    args = dict(horizon=2, known=("promo",))
    expected = forecast.predict(
        pd.concat(parts, ignore_index=True),
        {"ridge": forecast.regression(linear_model.Ridge(solver="svd"))},
        **args,
    )
    refs = ray_pooled.predict_ray_ridge(
        [*parts, pd.DataFrame()], as_of="2026-03-30", **args
    )
    first, second, empty = cluster.get(refs)
    assert empty.empty
    assert list(first["unique_id"]) == ["01", "01"]
    pd.testing.assert_frame_equal(
        _sort(pd.concat([first, second])), _sort(expected)
    )
    parts[1].loc[parts[1].ds.dt.day == 31, "known_at"] = pd.Timestamp(
        "2026-03-30"
    )
    with pytest.raises(ValueError, match="known_at"):
        ray_pooled.predict_ray_ridge(parts, **args)


def test_common_schedule(cluster):
    """Rejects split series and incompatible observed ranges before fitting."""
    ref = cluster.put(_frame(1))
    with pytest.raises(ValueError, match="Duplicate series"):
        ray_pooled.predict_ray_ridge([ref, ref])
    other = _frame(2)
    with pytest.raises(ValueError, match="common observed end"):
        ray_pooled.predict_ray_ridge([ref, other[other.ds.dt.day < 31]])
    with pytest.raises(ValueError, match="dense calendar"):
        ray_pooled.predict_ray_ridge([ref, other[other.ds.dt.day != 25]])
    late = _frame(1)
    late.loc[late.ds.dt.day == 18, "available_at"] = pd.Timestamp("2026-04-01")
    with pytest.raises(ValueError, match="No common published history"):
        ray_pooled.predict_ray_ridge([late, other[other.ds.dt.day > 18]])
    with pytest.raises(ValueError, match="as_of"):
        ray_pooled.predict_ray_ridge([ref], as_of="2026-04-02")


def test_staggered_live(cluster):
    """Keeps different starts within and across shards."""
    shards = [pd.concat([_frame(1), _frame(3)]), _frame(2)]
    options = dict(horizon=2, sample_weight="weight")
    expected = forecast.fit_regression(
        pd.concat(shards, ignore_index=True),
        forecast.regression(
            linear_model.Ridge(solver="svd"), strategy="direct"
        ),
        **options,
    ).predict()
    refs = ray_pooled.predict_ray_ridge(shards, strategy="direct", **options)
    actual = _sort(pd.concat(cluster.get(refs)))
    assert actual.n_train.tolist() == [30, 30, 29, 29, 28, 28]
    pd.testing.assert_frame_equal(actual[expected.columns], expected)
    shards[1].loc[shards[1].ds.dt.day == 30, "available_at"] = pd.Timestamp(
        "2026-04-01"
    )

    def delayed():
        refs = ray_pooled.predict_ray_ridge(
            shards, strategy="direct", max_history=27, **options
        )
        return _sort(pd.concat(cluster.get(refs)))

    before = delayed()
    assert before.n_train.tolist() == [27, 27, 27, 27, 26, 26]
    assert set(before.bridge) == {2}
    for shard in shards:
        shard.loc[shard.ds.dt.day >= 30, "y"] = 1e8
    pd.testing.assert_frame_equal(before, delayed())


def test_individual_cutoffs(cluster):
    """Matches direct forecasts fitted on manually aligned released tails."""
    parts = [_frame(i) for i in (1, 2, 3)]
    parts = [
        part[part.ds.dt.day <= 31 - i].copy() for i, part in enumerate(parts)
    ]
    origin = pd.Timestamp("2026-04-01")
    for part in parts:
        part["available_at"] = part.ds
    withheld = parts[1].ds.dt.day == 30
    parts[1].loc[withheld, "available_at"] = origin

    def predict():
        refs = ray_pooled.predict_ray_ridge(
            [parts[0], pd.concat(parts[1:])],
            strategy="direct",
            calendar=False,
            as_of=origin,
            per_series=True,
            sample_weight="weight",
            horizon=2,
        )
        return _sort(pd.concat(cluster.get(refs)))

    # Without date features or covariates, aligning the ends of each
    # published prefix by shifting dates preserves all training examples.
    aligned = [part[part.available_at < origin].copy() for part in parts]
    for part in aligned[1:]:
        part["ds"] += pd.Timedelta(2, "D")
    expected = forecast.fit_regression(
        pd.concat(aligned, ignore_index=True).drop(columns="available_at"),
        forecast.regression(
            linear_model.Ridge(solver="svd"), strategy="direct", calendar=False
        ),
        sample_weight="weight",
        horizon=4,
    ).predict()
    before = predict()
    assert before.bridge.tolist() == [0, 0, 2, 2, 2, 2]
    pd.testing.assert_series_equal(
        before.prediction,
        expected.prediction.iloc[[0, 1, 6, 7, 10, 11]].reset_index(drop=True),
    )
    parts[1].loc[withheld, "y"] = 1e9
    pd.testing.assert_frame_equal(before, predict())


def test_the_origin_defaults_to_the_date_after_the_last_row(cluster):
    """Both spellings give the same model, also for prepared features."""
    refs = [cluster.put(_frame(i)) for i in range(1, 4)]
    dated = ray_pooled.fit_ray_ridge(refs, as_of="2026-04-01").predict()
    plain = ray_pooled.fit_ray_ridge(refs).predict()
    pd.testing.assert_frame_equal(plain, dated)
    with ray_pooled.preprocess_ray_ridge(refs) as prepared:
        pd.testing.assert_frame_equal(prepared.fit().predict(), dated)


def test_short_and_ended_series_are_left_out_by_name(cluster):
    """The other series keep the forecasts that they have alone."""
    whole = [_frame(i) for i in range(1, 4)]
    ended = _frame(0).assign(unique_id="ended")
    ended = ended[ended["ds"] < "2026-03-20"]
    new = _frame(0).assign(unique_id="new")
    new = new[new["ds"] > "2026-03-28"]
    # A shard can hold series of both kinds.
    shards = [whole[0], pd.concat([whole[1], new]), whole[2], ended]
    fit = ray_pooled.fit_ray_ridge
    with pytest.raises(ValueError, match="new.*has 3|ended is 2026-03-20"):
        fit(shards)
    with pytest.warns(UserWarning, match="Left out ended, new. .* 7 rows"):
        model = fit(shards, short="skip")
    pd.testing.assert_frame_equal(model.predict(), fit(whole).predict())
    with pytest.raises(ValueError, match="No series has the 7 rows"):
        fit([new], short="skip")
    with pytest.raises(ValueError, match="short must be"):
        fit(whole, short="drop")
    assert cluster.is_initialized()
