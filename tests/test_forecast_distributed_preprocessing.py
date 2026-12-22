# SPDX-License-Identifier: SUL-1.0
"""Tests reusable worker-resident training examples on a live cluster."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _distributed_fit as training
from falak_ml.forecast.distributed import (
    fit_distributed,
    load_distributed,
)
from falak_ml.forecast.distributed_frame import fit_distributed_frame
from falak_ml.forecast.distributed_preprocessing import (
    preprocess_distributed,
)
from falak_ml.forecast.fitted import preprocess_regression
from falak_ml.forecast.pooled import distributed_model
from falak_ml.forecast.regression import regression
from falak_ml.forecast.transforms import transform


@pytest.fixture(name="client", scope="module")
def _client():
    """Fits on two Dask processes without setting a default scheduler."""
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


def _features():
    return dict(lags=[1, 2], windows=[3], ewm=[0.4], scale=True, calendar=False)


def _model(client, partitions=1):
    lgb = pytest.importorskip("lightgbm.dask")
    return distributed_model(
        client,
        **_features(),
        log1p=True,
        differences=(1, 3),
        partitions=partitions,
        mix_rows=True,
        estimator=lgb.DaskLGBMRegressor(
            n_estimators=3, num_leaves=3, min_child_samples=4, verbosity=-1
        ),
    )


def _data():
    dates = pd.date_range("2024-01-01", periods=48)
    data = pd.DataFrame(
        {
            "ds": np.tile(dates, 3),
            "unique_id": np.repeat(["a", "b", "c"], len(dates)),
        }
    )
    rng = np.random.default_rng(8)
    data["y"] = np.exp(rng.normal(0, 0.3, len(data))) * np.repeat(
        [1, 10, 300], len(dates)
    )
    data["weight"] = rng.uniform(0.2, 2, len(data))
    data.loc[data.unique_id == "b", "weight"] = 0
    data["promo"] = rng.integers(0, 2, len(data))
    data["known_at"] = data.ds - pd.Timedelta(1, "D")
    data.loc[12, "known_at"] = dates[12]
    data["available_at"] = data.ds
    data.loc[21, "available_at"] = dates[23]
    return data.iloc[4:].sample(frac=1, random_state=42).reset_index(drop=True)


def _partition(data):
    dd = pytest.importorskip("dask.dataframe")
    return dd.from_pandas(data, npartitions=4, sort=False)


def _ordered(rows):
    return rows.sort_values(["unique_id", "ds"]).reset_index(drop=True)


@pytest.mark.parametrize("partitioned", [True, False])
def test_matrix_matches_local_release_filters(client, partitioned):
    data = _data()
    model = transform(regression(**_features()), differences=(1, 3), log1p=True)
    args = dict(known=["promo"], sample_weight="weight", horizon=2)
    local = preprocess_regression(data, model, **args)
    expected = local.to_frame()
    origin = data.ds.max() + pd.Timedelta(1, "D")
    panel = _partition(data) if partitioned else data
    with preprocess_distributed(
        panel, _model(client, partitions=3), as_of=origin, **args
    ) as prepared:
        assert prepared.origin == origin
        assert prepared.feature_names == local.feature_names
        rows = client.compute(prepared.to_frame()).result()
        assert prepared.training_rows == (len(rows),)
        assert set(rows.unique_id) == {"a", "c"}
        blocked = pd.to_datetime(["2024-01-13", "2024-01-23", "2024-01-24"])
        assert not rows.loc[rows.unique_id == "a", "ds"].isin(blocked).any()
        pd.testing.assert_frame_equal(
            _ordered(rows),
            _ordered(expected[expected.sample_weight > 0]),
            check_dtype=False,
        )
        checkpoint = prepared.fit()
        assert checkpoint.training_rows == prepared.training_rows
        result = checkpoint.to_local().predict(future=_future(checkpoint))
        assert len(result) == 6
        assert np.isfinite(result.prediction).all()


def _future(checkpoint):
    future = checkpoint.make_future_dataframe()
    return future.assign(
        promo=1.0, known_at=future.ds.min() - pd.Timedelta(1, "D")
    )


def test_reuse_across_boosters(client, tmp_path, monkeypatch):
    xgb = pytest.importorskip("xgboost.dask")
    other = xgb.DaskXGBRegressor(
        n_estimators=3, max_depth=2, tree_method="hist"
    )
    panel = _partition(_data())
    model = _model(client)
    args = dict(known=["promo"], sample_weight="weight", horizon=3)
    first = fit_distributed_frame(panel, model, **args)
    second = fit_distributed_frame(
        panel, dataclasses.replace(model, estimator=other), **args
    )
    future = _future(first)

    def fail(*_args, **_kwargs):
        raise AssertionError("A cached fit must reuse worker rows")

    with preprocess_distributed(panel, model, **args) as prepared:
        monkeypatch.setattr(training, "_build", fail)
        with pytest.raises(TypeError, match="DaskLGBMRegressor"):
            prepared.fit(object())
        cached = prepared.fit()
        alternate = prepared.fit(other)
        assert cached.training_rows == alternate.training_rows
        assert cached.training_rows == prepared.training_rows
    with pytest.raises(ValueError, match="closed"):
        prepared.fit()
    with pytest.raises(ValueError, match="closed"):
        prepared.to_frame()
    prepared.close()
    path = tmp_path / "xgb.zip"
    alternate.save(path)
    recovered = load_distributed(path)
    for actual, expected in (
        (cached, first),
        (alternate, second),
        (recovered, second),
    ):
        pd.testing.assert_frame_equal(
            actual.to_local().predict(future=future),
            expected.to_local().predict(future=future),
        )


def test_plain_fit_and_inspection_are_independent(client):
    data = _data()[["ds", "y", "unique_id"]]
    model = dataclasses.replace(
        _model(client), log1p=False, differences=(), scale=False
    )
    first = fit_distributed(data, model)
    with preprocess_distributed(data, model) as prepared:
        rows = client.compute(prepared.to_frame()).result()
        assert "sample_weight" not in rows
        np.testing.assert_array_equal(rows.actual, rows.target)
        rows.iloc[:, -1] = -999.0
        assert prepared.training_rows == first.training_rows
        actual = prepared.fit()
    pd.testing.assert_frame_equal(actual.predict(), first.predict())


@pytest.mark.parametrize("partitioned", [True, False])
def test_invalid_panel_is_rejected_before_fit(client, partitioned):
    model = _model(client)
    data = _data()

    def prepare():
        panel = _partition(data) if partitioned else data
        return preprocess_distributed(panel, model, as_of="2024-02-18")

    with pytest.raises(ValueError, match="as_of"):
        preprocess_distributed(data, model, as_of="2024-02-17")
    data.loc[data.ds == data.ds.max(), "available_at"] = pd.Timestamp(
        "2024-02-18"
    )
    with pytest.raises(ValueError, match="available_at"):
        prepare()
