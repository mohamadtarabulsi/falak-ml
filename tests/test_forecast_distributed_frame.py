# SPDX-License-Identifier: SUL-1.0
"""Checks worker-resident fits and future inputs across real Dask partitions."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.distributed import (
    fit_distributed,
    load_distributed,
)
from falak_ml.forecast.distributed_frame import fit_distributed_frame
from falak_ml.forecast.pooled import distributed_model


@pytest.fixture(name="client", scope="module")
def _client():
    """Uses a non-default client so the library must route work explicitly."""
    distributed = pytest.importorskip("distributed")
    pytest.importorskip("dask.dataframe")
    pytest.importorskip("lightgbm.dask")
    with distributed.LocalCluster(
        host="127.0.0.1",
        processes=True,
        n_workers=2,
        threads_per_worker=1,
        dashboard_address="127.0.0.1:0",
        scheduler_kwargs={"dashboard": False},
        memory_limit=0,
    ) as cluster:
        with distributed.Client(cluster, set_as_default=False) as client:
            client.wait_for_workers(2, timeout=30)
            yield client


def _config(client):
    """Makes one shallow tree with a known feature effect."""
    lightgbm = pytest.importorskip("lightgbm.dask")
    return distributed_model(
        client,
        lags=[1, 2],
        windows=[3],
        ewm=[],
        calendar=False,
        partitions=2,
        estimator=lightgbm.DaskLGBMRegressor(
            n_estimators=1, num_leaves=2, verbosity=-1, learning_rate=0.5
        ),
    )


def _table(frame):
    """Splits each complete series across partitions and mixes the IDs."""
    dd = pytest.importorskip("dask.dataframe")
    shuffled = frame.sample(frac=1, random_state=42).reset_index(drop=True)
    return dd.from_pandas(shuffled, npartitions=5, sort=False)


def _data():
    """Builds ragged history with two separate release delays."""
    dates = pd.date_range("2025-01-01", periods=52)
    frame = pd.MultiIndex.from_product(
        [[1, 2, 11], dates], names=["unique_id", "ds"]
    ).to_frame(index=False)
    frame["promo"] = np.random.default_rng(3).integers(0, 2, len(frame))
    frame["known_at"] = dates[0] - pd.Timedelta(1, "D")
    frame["available_at"] = frame["ds"]
    frame.loc[15, "known_at"] = dates[15]
    frame.loc[20, "available_at"] = dates[21]
    frame["y"] = 10.0 * frame["promo"]
    return frame.drop(index=[0, 1, 52])


def _collect(client, result):
    """Fetches only requested outputs and normalizes Dask string storage."""
    dd = pytest.importorskip("dask.dataframe")
    assert isinstance(result, dd.DataFrame)
    return client.compute(result).result().astype({"unique_id": str})


def _guard(function):
    """Fails if a training partition is retrieved through a client API."""

    def checked(*args, **kwargs):
        result = function(*args, **kwargs)
        for value in result if isinstance(result, (list, tuple)) else [result]:
            assert not isinstance(value, pd.DataFrame)
        return result

    return checked


def test_worker_fit_prediction_and_checkpoint(client, tmp_path, monkeypatch):
    frame = _data()
    config = _config(client)
    options = {"known": ["promo"], "horizon": 2}
    expected = fit_distributed(frame, config, **options)
    cls = pytest.importorskip("distributed").Future
    with monkeypatch.context() as patch:
        patch.setattr(client, "gather", _guard(client.gather))
        patch.setattr(cls, "result", _guard(cls.result))
        model = fit_distributed_frame(
            _table(frame), config, as_of=expected.origin, **options
        )
    assert model.training_rows == expected.training_rows
    assert model.training_rows == (len(frame) - 11,)
    template = expected.make_future_dataframe()
    pd.testing.assert_frame_equal(
        _collect(client, model.make_future_dask()), template
    )
    future = template.assign(promo=[0, 1] * 3, known_at="2025-01-01")
    result = _collect(client, model.predict_dask(future=_table(future)))
    pd.testing.assert_frame_equal(result, expected.predict(future=future))
    assert result["prediction"].nunique() == 2
    path = tmp_path / "worker.npz"
    model.save(path)
    offline = load_distributed(path)
    pd.testing.assert_frame_equal(offline.predict(future=future), result)
    with pytest.raises(ValueError, match="client"):
        offline.predict_dask(future=_table(future))
    online = load_distributed(path, client=client, partitions=1)
    pd.testing.assert_frame_equal(
        _collect(client, online.predict_dask(future=_table(future))), result
    )


def test_incomplete_future_grid(client, monkeypatch):
    model = fit_distributed(
        _data(), _config(client), known=["promo"], horizon=3
    )
    grid = model.make_future_dataframe()
    partial = grid.iloc[[1, 2, 4]].copy()
    cls = pytest.importorskip("distributed").Future
    for supplied in (partial, grid.iloc[[-1]], grid.head(0), grid):
        expected = grid.drop(index=supplied.index).reset_index(drop=True)
        pd.testing.assert_frame_equal(
            model.get_missing_future(supplied), expected
        )
        with monkeypatch.context() as patch:
            patch.setattr(client, "gather", _guard(client.gather))
            patch.setattr(cls, "result", _guard(cls.result))
            jobs = model.get_missing_future_dask(_table(supplied))
        actual = _collect(client, jobs).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected)
    for bad, message in [
        (pd.concat([partial, partial]), "More than one row for 1 on"),
        (partial.assign(unique_id="unknown"), "Unexpected"),
        (partial.assign(ds="2024-01-01"), "More than one row for 1 on"),
    ]:
        with pytest.raises(ValueError, match=message):
            _collect(client, model.get_missing_future_dask(_table(bad)))


def test_bad_history(client):
    frame = _data()
    config = _config(client)
    origin = pd.Timestamp("2025-02-22")
    with pytest.raises(TypeError, match="Dask DataFrame"):
        fit_distributed_frame(frame, config)
    with pytest.raises(ValueError, match="nonempty"):
        fit_distributed_frame(_table(frame.iloc[:0]), config)
    broken = frame.iloc[:1]
    for bad, message in [
        (pd.concat([frame, broken]), "Duplicate"),
        (frame.drop(index=103), "end together"),
        (frame.assign(available_at=origin), "available_at"),
        (frame.assign(known_at=origin), "known_at"),
    ]:
        with pytest.raises(ValueError, match=message):
            fit_distributed_frame(_table(bad), config, known=["promo"])
    with pytest.raises(ValueError, match="as_of"):
        fit_distributed_frame(_table(frame), config, as_of="2025-02-21")


def test_bad_future(client):
    model = fit_distributed_frame(
        _table(_data()), _config(client), known=["promo"], horizon=2
    )
    with pytest.raises(ValueError, match="future"):
        model.predict_dask()
    future = model.make_future_dataframe().assign(
        promo=1, known_at="2025-01-01"
    )
    for bad, message in [
        (future.iloc[:-2], "fitted series IDs"),
        (future.iloc[:-1], "one row"),
        (pd.concat([future, future.iloc[:1]]), "one row"),
        (future.assign(ds=model.origin), "one row"),
        (future.assign(known_at=model.origin), "known_at"),
        (future.drop(columns=["promo"]), "Missing columns"),
        (future.assign(y=0), "without y"),
    ]:
        with pytest.raises(ValueError, match=message):
            _collect(client, model.predict_dask(future=_table(bad)))


def test_single_series_without_future(client):
    frame = _data().query("unique_id == 11").drop(columns="unique_id")
    model = fit_distributed_frame(_table(frame), _config(client))
    pd.testing.assert_frame_equal(
        _collect(client, model.predict_dask(3)), model.predict(3)
    )


def test_disagreeing_id_types(client):
    dask = pytest.importorskip("dask")
    dd = pytest.importorskip("dask.dataframe")
    with dask.config.set({"dataframe.convert-string": False}):
        frame = _data().iloc[:52].copy()
        frame["unique_id"] = frame["unique_id"].astype(object)
        frame.iloc[26:, 0] = "1"
        parts = dd.from_pandas(frame, npartitions=2)
        with pytest.raises(ValueError, match="only strings"):
            fit_distributed_frame(parts, _config(client))


def _split():
    """Includes an excluded row for each kind of delayed release or weight."""
    data = _data()
    cutoff = pd.Timestamp("2025-02-07")
    arrivals = data[data["ds"] >= cutoff].copy()
    arrivals["importance"] = 1.0 + arrivals["promo"]
    arrivals.loc[38, "known_at"] = arrivals.loc[38, "ds"]
    arrivals.loc[40, "available_at"] = arrivals.loc[41, "ds"]
    arrivals.loc[42, "importance"] = 0
    return data[data["ds"] < cutoff], arrivals


def test_offline_refresh_to_parquet(client, tmp_path, monkeypatch):
    initial, arrivals = _split()
    config = _config(client)
    trained = fit_distributed(initial, config, horizon=2, known=["promo"])
    path = tmp_path / "original.npz"
    trained.save(path)
    source = load_distributed(path)
    expected = source.refresh(arrivals, config, sample_weight="importance")
    future = expected.make_future_dataframe().assign(
        promo=[0, 1] * 3, known_at="2025-02-21"
    )
    output = tmp_path / "predictions"
    cls = pytest.importorskip("distributed").Future
    with monkeypatch.context() as patch:
        patch.setattr(client, "gather", _guard(client.gather))
        patch.setattr(cls, "result", _guard(cls.result))
        model = source.refresh_dask(
            _table(arrivals),
            config,
            sample_weight="importance",
            as_of="2025-02-22",
        )
        with client.as_current():
            result = model.predict_dask(future=_table(future))
            result.to_parquet(output, write_index=False)
    assert source.origin == arrivals["ds"].min()
    assert model.n_trees == source.n_trees + 1
    assert model.training_rows == expected.training_rows == (len(arrivals) - 3,)
    assert len(list(output.glob("*.parquet"))) == 2
    actual = pd.read_parquet(output).astype({"unique_id": str})
    actual = actual.sort_values(["unique_id", "ds"], ignore_index=True)
    pd.testing.assert_frame_equal(actual, expected.predict(future=future))
    model.save(tmp_path / "refreshed.npz")
    local = load_distributed(tmp_path / "refreshed.npz")
    pd.testing.assert_frame_equal(local.predict(future=future), actual)


def test_update_dask_atomicity_and_release_rules(client, tmp_path):
    initial, arrivals = _split()
    config = _config(client)
    model = fit_distributed(initial, config)
    original = model.predict(2)
    path = tmp_path / "model.npz"
    model.save(path)
    local = load_distributed(path)
    with pytest.raises(ValueError, match="client"):
        local.update_dask(_table(arrivals))
    with pytest.raises(ValueError, match="fitted series IDs"):
        model.update_dask(_table(arrivals.query("unique_id != 2")))
    with pytest.raises(ValueError, match="as_of"):
        model.update_dask(_table(arrivals), as_of="2025-02-21")
    late = arrivals.copy()
    late.loc[103, "available_at"] = pd.Timestamp("2025-02-22")
    for bad in [
        late,
        arrivals.drop(index=103),
        pd.concat([arrivals, arrivals.iloc[:1]]),
        arrivals[arrivals["ds"] > model.origin],
        pd.concat([initial, arrivals]),
    ]:
        with pytest.raises(
            ValueError,
            match="available_at|Duplicate|end together|consecutive|contiguous",
        ):
            model.update_dask(_table(bad))
        with pytest.raises(
            ValueError,
            match="available_at|Duplicate|end together|checkpoint origin",
        ):
            model.refresh_dask(_table(bad), config)
    pd.testing.assert_frame_equal(model.predict(2), original)
    assert model.update_dask(_table(arrivals), as_of="2025-02-22") is model
    assert model.n_trees == local.n_trees
    local.update(arrivals)
    pd.testing.assert_frame_equal(
        _collect(client, model.predict_dask(2)), local.predict(2)
    )


def test_dask_transfer_and_subset_checkpoint(client, tmp_path):
    initial, arrivals = _split()
    config = _config(client)
    model = fit_distributed(initial, config, horizon=3)
    selected = model.subset([2, 1])
    expected = model.predict().query("unique_id != '11'").reset_index(drop=True)
    pd.testing.assert_frame_equal(
        _collect(client, selected.predict_dask()), expected
    )
    with pytest.raises(ValueError, match="new series IDs"):
        selected.transfer_dask(_table(initial.query("unique_id == 11")))
    incoming = initial.assign(unique_id=initial["unique_id"] + 20)
    with pytest.raises(ValueError, match="precede"):
        selected.transfer_dask(
            _table(
                incoming[incoming["ds"] < model.origin - pd.Timedelta(1, "D")]
            )
        )
    transferred = selected.transfer_dask(_table(incoming), as_of=model.origin)
    want = model.predict()
    want["unique_id"] = (want["unique_id"].astype(int) + 20).astype(str)
    want = want.sort_values(["unique_id", "ds"], ignore_index=True)
    pd.testing.assert_frame_equal(
        _collect(client, transferred.predict_dask()), want
    )
    added = arrivals.assign(unique_id=arrivals["unique_id"] + 20)
    refreshed = transferred.refresh_dask(_table(added), config)
    path = tmp_path / "new.npz"
    refreshed.save(path)
    restored = load_distributed(path, client=client)
    with pytest.raises(ValueError, match="new series IDs"):
        restored.transfer_dask(_table(_data()))
    assert restored.origin == pd.Timestamp("2025-02-22")
    assert selected.origin == model.origin == transferred.origin


def test_worker_callbacks(client):
    model = fit_distributed_frame(
        _table(_data()), _config(client), horizon=3, known=["promo"]
    )
    future = model.make_future_dataframe().assign(
        promo=0, known_at="2025-01-01"
    )

    def before(frame):
        assert 1 <= len(frame) <= 2
        return frame.assign(known_promo=1.0)

    def after(values):
        assert 1 <= len(values) <= 2
        return values + 5.0

    result = model.predict_dask(
        future=_table(future), before_predict=before, after_predict=after
    )
    expected = model.predict(
        future=future.assign(promo=1), after_predict=lambda values: values + 5
    )
    baseline = model.predict(future=future)
    assert (expected["prediction"] > baseline["prediction"] + 5).all()
    pd.testing.assert_frame_equal(_collect(client, result), expected)
    with pytest.raises(TypeError, match="callable before_predict"):
        model.predict_dask(before_predict=42)
    invalid = model.predict_dask(
        future=_table(future), after_predict=lambda values: values.to_numpy()
    )
    with pytest.raises(ValueError, match="preserve index"):
        _collect(client, invalid)
