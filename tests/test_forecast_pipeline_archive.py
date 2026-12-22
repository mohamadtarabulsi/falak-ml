# SPDX-License-Identifier: SUL-1.0
"""Checks prediction, publication boundaries and pipeline archive validation."""

import hashlib
import json
import struct

import numpy as np
import pandas as pd
import pytest
from sklearn import dummy
from sklearn import preprocessing

from falak_ml import forecast

_HEADER = struct.Struct("<8sI")


def _sales(freq="D"):
    """Returns two stores with a shared calendar and different scales."""
    dates = pd.date_range("2025-01-01", periods=60, freq=freq)
    day = np.arange(len(dates))
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": store,
                    "ds": dates,
                    "y": size * (20 + day // 7 + day % 7),
                    "price": size * (5 + day % 3),
                    "tax": size + day % 4,
                    "known_at": "2024-12-01",
                }
            )
            for store, size in [("north", 1), ("south", 4)]
        ]
    )


def test_archived_forecast_matches_released_backtest(tmp_path):
    sales = _sales()
    pipe = forecast.PanelPipeline(
        forecast.PanelStep("boxcox"),
        forecast.PanelStep(preprocessing.StandardScaler(), global_fit=True),
        forecast.PanelStep("robust", columns=("price", "tax")),
        forecast.PanelStep(
            preprocessing.MinMaxScaler(feature_range=(-2, 3)),
            columns=("price",),
            global_fit=True,
        ),
    )
    recipe = forecast.regression(scale=False)
    expected = forecast.backtest(
        sales,
        {"ridge": pipe.wrap(recipe)},
        horizon=10,
        windows=1,
        known=("price", "tax"),
    )
    fitted = pipe.fit(sales, origin="2025-02-20")
    future = sales.loc[sales.ds >= fitted.origin].drop(columns="y")
    model = fitted.fit_regression(recipe, horizon=10)
    predicted = model.predict(future=future)
    keys = ["unique_id", "ds"]
    columns = ["prediction", "reference"]
    pd.testing.assert_frame_equal(
        predicted.set_index(keys)[columns].sort_index(),
        expected.set_index(keys)[columns].sort_index(),
    )

    path = tmp_path / "pipeline.falak"
    model.save(path)
    restored = forecast.FittedPipeline.load(str(path))
    assert restored.origin == fitted.origin
    pd.testing.assert_frame_equal(
        restored.predict(future=future.sample(frac=1, random_state=7)),
        predicted,
    )
    pd.testing.assert_frame_equal(
        restored.transform_future(future), fitted.transform_future(future)
    )
    pd.testing.assert_frame_equal(
        restored.inverse_transform(restored.transform(sales)),
        sales,
        check_dtype=False,
        check_exact=False,
    )
    with pytest.raises(ValueError, match="training panel"):
        restored.fit_regression()
    with pytest.raises(ValueError, match="known_at"):
        restored.predict(
            future=future.assign(known_at=restored.origin, price=np.nan)
        )
    planned = restored.predict(future=future.drop(columns="known_at"))
    pd.testing.assert_frame_equal(planned, predicted)
    with pytest.raises(ValueError, match="exclude y"):
        restored.predict(future=future.assign(y=0))
    with pytest.raises(ValueError):
        restored.predict(future=future.iloc[1:])


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_sparse_weekly_forecast_and_resave(strategy, tmp_path):
    sales = _sales("W-SUN")
    pipe = forecast.PanelPipeline(
        forecast.PanelStep("boxcox", power=0),
        forecast.PanelStep(
            preprocessing.StandardScaler(with_mean=False, with_std=False)
        ),
        forecast.PanelStep(preprocessing.RobustScaler(with_centering=False)),
    )
    model = pipe.fit(sales, freq="W-SUN").fit_regression(
        forecast.regression(strategy=strategy), horizon=[1, 3]
    )
    path = tmp_path / "weekly.falak"
    model.save(str(path))
    restored = forecast.FittedPipeline.load(path)
    restored.save(path)
    result = forecast.FittedPipeline.load(path).predict()
    pd.testing.assert_frame_equal(result, model.predict())
    pd.testing.assert_frame_equal(
        result, model.predict(future=result[["unique_id", "ds"]])
    )
    expected = sales.groupby("unique_id").y.last()
    np.testing.assert_allclose(result.reference, result.unique_id.map(expected))
    assert sorted(result.ds.unique()) == list(
        pd.date_range(start=model.origin, periods=2, freq="2W-SUN")
    )


def test_incomplete_pipeline_and_delayed_labels(tmp_path):
    sales = _sales()
    pipe = forecast.PanelPipeline(forecast.PanelStep("standard"))
    fitted = pipe.fit(sales)
    with pytest.raises(TypeError, match="regression"):
        fitted.fit_regression(forecast.seasonal(7))
    with pytest.raises(ValueError, match="fit_regression"):
        fitted.predict()
    with pytest.raises(ValueError, match="fit_regression"):
        fitted.save(tmp_path / "incomplete", data_only=True)
    delayed = sales.assign(available_at=sales.ds.shift(-1))
    delayed.loc[sales.ds == sales.ds.max(), "available_at"] = fitted.origin
    with pytest.raises(ValueError, match="period before origin"):
        pipe.fit(delayed).fit_regression()


@pytest.mark.parametrize(
    "stage, estimator, message",
    [
        (preprocessing.FunctionTransformer(), None, "Unsupported pipeline"),
        (preprocessing.MinMaxScaler(clip=True), None, "clipping"),
        ("minmax", dummy.DummyRegressor(), "Unsupported estimator"),
    ],
)
def test_rejects_unsupported_archives(stage, estimator, message, tmp_path):
    path = tmp_path / "existing"
    path.write_bytes(b"original")
    pipe = forecast.PanelPipeline(forecast.PanelStep(stage))
    fitted = pipe.fit(_sales()).fit_regression(forecast.regression(estimator))
    with pytest.raises(ValueError, match=message):
        fitted.save(path, data_only=True)
    assert path.read_bytes() == b"original"


@pytest.fixture(scope="module", name="archive")
def _archive(tmp_path_factory):
    sample = forecast.PanelPipeline(
        forecast.PanelStep("boxcox", power=0),
        forecast.PanelStep("standard", columns=("price",), global_fit=True),
    )
    path = tmp_path_factory.mktemp("sample") / "archive.falak"
    sample.fit(_sales()).fit_regression().save(path)
    return path.read_bytes()


def _parts(archive):
    _, size = _HEADER.unpack_from(archive)
    end = _HEADER.size + size
    return archive[_HEADER.size : end], archive[end:-32]


def _pack(metadata, nested):
    """Recomputes integrity checks to exercise the metadata validators."""
    header = _HEADER.pack(b"FALAKPIP", len(metadata))
    payload = header + metadata + nested
    return payload + hashlib.sha256(payload).digest()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda obj: obj.update(version=2),
        lambda obj: obj.update(version=True),
        lambda obj: obj.update(stages=[]),
        lambda obj: obj.update(extra="unexpected"),
        lambda obj: obj["stages"][0].update(extra=True),
        lambda obj: obj["stages"][0].update(kind="custom.Loader"),
        lambda obj: obj["stages"][0].update(states={}),
        lambda obj: obj["stages"][0].update(global_fit="yes"),
        lambda obj: obj["stages"][0].update(power=True),
        lambda obj: obj["stages"][0].update(power=1),
        lambda obj: obj["stages"][0]["states"].update(north=[[0, 1], [1]]),
        lambda obj: obj["stages"][0]["states"].update(north=[[False], [1]]),
        lambda obj: obj["stages"][0]["states"].update(south=[[0], [np.inf]]),
        lambda obj: obj["stages"][1].update(states={"": [[0], [0]]}),
        lambda obj: obj["stages"][1].update(columns=["units"]),
        lambda obj: obj["stages"][1].update(columns=["ds"]),
    ],
)
def test_validates_stages_before_loading(archive, mutate, tmp_path):
    metadata, nested = _parts(archive)
    obj = json.loads(metadata)
    mutate(obj)
    path = tmp_path / "bad-stage"
    path.write_bytes(_pack(json.dumps(obj).encode(), nested))
    with pytest.raises(ValueError, match="Invalid pipeline archive"):
        forecast.FittedPipeline.load(path)


def test_out_of_bounds_estimated_power(archive, tmp_path):
    metadata, nested = _parts(archive)
    obj = json.loads(metadata)
    stage = obj["stages"][0]
    stage["power"] = None
    stage["states"]["north"] = [[3], [1]]
    path = tmp_path / "power"
    path.write_bytes(_pack(json.dumps(obj).encode(), nested))
    with pytest.raises(ValueError, match="Box-Cox exponent"):
        forecast.FittedPipeline.load(path)


def test_archive_framing_and_nested_integrity(archive, tmp_path):
    metadata, nested = _parts(archive)
    path = tmp_path / "corrupt"
    for invalid in (
        archive[:5],
        b"broken" + archive[6:],
        archive[:-1],
        archive + b"junk",
        _HEADER.pack(b"FALAKPIP", 2**32 - 1) + archive[_HEADER.size :],
        _pack(b'{"version":1,' + metadata[1:], nested),
        _pack(metadata, nested[:-1]),
    ):
        path.write_bytes(invalid)
        with pytest.raises(ValueError, match="[Pp]ipeline"):
            forecast.FittedPipeline.load(path)
