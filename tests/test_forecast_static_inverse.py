# SPDX-License-Identifier: SUL-1.0
"""Deployment and inversion checks for fitted static features."""

import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _shops():
    data = pd.DataFrame(
        {
            "unique_id": ["002", "NA", "007"],
            "ds": "2026-01-01",
            "area": [1e-17, 50.4, 3.0],
            "region": ["West", "Ouest", "West"],
            "zone": [7, 0, 7],
            "static_at": [
                "2025-12-31T19:00:00.000000001-02:00",
                "2025-12-31T19:00:00.000000002-02:00",
                "2025-12-31T19:00:00.000000003-02:00",
            ],
            "y": [1.5, 2.2, 0.3],
        },
        index=[3, 7, 7],
    )
    result = pd.concat([data, data.assign(ds="2026-01-02")])
    result.attrs["source"] = "sales"
    return result


@pytest.mark.parametrize("scale", [True, False])
def test_static_archive_and_inverse(tmp_path, scale):
    data = _shops()
    encoder = forecast.fit_static_encoder(
        data, numeric=["area"], categorical=["zone", "region"], scale=scale
    )
    path = tmp_path / "shops.json"
    encoder.save(path)
    assert "y" not in json.loads(path.read_text("utf-8"))["attributes"]
    loaded = forecast.StaticEncoder.load(path)
    assert loaded.categories == {"zone": (0, 7), "region": ("Ouest", "West")}
    encoded = loaded.transform(data)
    pd.testing.assert_frame_equal(encoded, encoder.transform(data))
    pd.testing.assert_frame_equal(loaded.inverse_transform(encoded), data)
    raw = encoded.drop(columns=["area", "region", "zone"])
    recovered = loaded.inverse_transform(raw)
    assert recovered.attrs == data.attrs
    pd.testing.assert_frame_equal(
        recovered[data.columns], data, check_dtype=False, check_exact=True
    )
    new = data.iloc[[1]].assign(unique_id="C", area=12.3)
    compact = loaded.transform(new).drop(columns=["area", "region", "zone"])
    decoded = loaded.inverse_transform(compact)
    np.testing.assert_allclose(decoded.area, 12.3)
    assert decoded["region"].item() == "Ouest"
    assert decoded["zone"].item() == 0
    with pytest.raises(ValueError, match="static_at"):
        loaded.inverse_transform(compact.drop(columns="static_at"))
    with pytest.raises(ValueError, match="changed"):
        loaded.transform(data.assign(static_at="2025-12-31"))


def test_static_deployment_with_regression(tmp_path):
    first = pd.DataFrame(
        {
            "ds": pd.date_range("2026-01-01", periods=24),
            "unique_id": "A",
            "y": np.arange(24, dtype=float),
            "area": 2,
        }
    )
    data = pd.concat([first, first.assign(unique_id="B", area=6)])
    encoder = forecast.fit_static_encoder(data, numeric=["area"])
    fitted = forecast.fit_regression(
        encoder.transform(data), horizon=3, static=encoder.feature_names
    )
    new = first.assign(unique_id="C", area=4)
    expected = fitted.transfer(encoder.transform(new)).predict()
    encoder.save(tmp_path / "area.json")
    forecast.save_regression(fitted, tmp_path / "sales.zip")
    shops = forecast.StaticEncoder.load(tmp_path / "area.json")
    sales = forecast.load_regression(tmp_path / "sales.zip")
    encoded = shops.transform(new)
    pd.testing.assert_frame_equal(sales.transfer(encoded).predict(), expected)
    assert (
        shops.inverse_transform(encoded.drop(columns="area")).area.eq(4).all()
    )


def test_unknown_static_label_needs_original_values(tmp_path):
    data = _shops()
    encoder = forecast.fit_static_encoder(
        data, categorical=["region"], unknown="ignore"
    )
    path = tmp_path / "regions"
    encoder.save(path)
    loaded = forecast.StaticEncoder.load(path)
    new = data.iloc[[0]].assign(unique_id="C", region="North")
    encoded = loaded.transform(new)
    pd.testing.assert_frame_equal(loaded.inverse_transform(encoded), new)
    with pytest.raises(ValueError, match="Cannot recover unknown"):
        loaded.inverse_transform(encoded.drop(columns="region"))


@pytest.mark.parametrize("codes", [[1, 1], [0.1, 0.9], [0, -1], [1e-15, 1]])
def test_reject_invalid_indicators(codes):
    data = _shops()
    encoder = forecast.fit_static_encoder(data, categorical=["region"])
    frame = encoder.transform(data.iloc[[0]])
    frame[list(encoder.feature_names)] = codes
    with pytest.raises(ValueError, match="one-hot"):
        encoder.inverse_transform(frame)


def test_reject_changed_features():
    data = _shops()
    encoder = forecast.fit_static_encoder(
        data, categorical=["region"], numeric=["area"]
    )
    frame = encoder.transform(data.iloc[[0]])
    with pytest.raises(ValueError, match="disagree"):
        encoder.inverse_transform(
            frame.assign(static_num_area=0).drop(columns="area")
        )
    with pytest.raises(ValueError, match="disagree"):
        encoder.inverse_transform(
            frame.assign(static_cat_0_region=1, static_cat_1_region=0)
        )
    with pytest.raises(ValueError, match="constant"):
        encoder.inverse_transform(
            encoder.transform(data).assign(static_num_area=np.arange(len(data)))
        )
    with pytest.raises(ValueError, match="Missing numeric"):
        encoder.inverse_transform(frame.drop(columns="static_cat_0_region"))


@pytest.mark.parametrize(
    "bad",
    [
        {"format": "unknown"},
        {"numeric": "area"},
        {"scale": 1},
        {"attributes": {}},
        {"attributes": {"unique_id": [], "area": []}},
        {"attributes": {"unique_id": ["A"], "area": [True]}},
        {"attributes": {"unique_id": ["A", "A"], "area": [1.0, 1.0]}},
        {
            "attributes": {
                "unique_id": ["A"],
                "area": [1.0],
                "static_at": [pd.Timestamp.max.isoformat()],
            }
        },
    ],
)
def test_static_archive_validation(tmp_path, bad):
    path = tmp_path / "shops"
    forecast.fit_static_encoder(_shops(), numeric=["area"]).save(path)
    config = json.loads(path.read_text("utf-8"))
    path.write_text(json.dumps({**config, **bad}), "utf-8")
    with pytest.raises(ValueError):
        forecast.StaticEncoder.load(path)


def test_reject_duplicate_keys(tmp_path):
    path = tmp_path / "shops"
    path.write_text('{"format":"one", "format":"two"}', "utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        forecast.StaticEncoder.load(path)
