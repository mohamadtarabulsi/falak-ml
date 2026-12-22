# SPDX-License-Identifier: SUL-1.0
"""Checks frozen static columns, release safety and out-of-series forecasts."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.static import fit_static_encoder


def _shop(name="A", area=20, region="north", days=22):
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range(end="2026-01-31", periods=days),
            "y": [area / 5 + day % 7 for day in range(days)],
            "area": area,
            "region": region,
            "static_at": "2025-12-31",
        }
    )


def _train():
    return pd.concat([_shop(), _shop("B", 40, "west", 14)])


def _fit(training, **settings):
    return fit_static_encoder(
        training, numeric=["area"], categorical=["region"], **settings
    )


def test_frozen_series_weights():
    """Unequal lengths do not reweight scale or import unused categories."""
    training = _train().sample(frac=1, random_state=123)
    training["region"] = pd.Categorical(
        training["region"], categories=["east", "west", "north"]
    )
    training.attrs["note"] = "keep"
    original = training.copy()
    encoder = _fit(training)
    assert encoder.categories == {"region": ("north", "west")}
    assert encoder.feature_names == (
        "static_num_area",
        "static_cat_0_region",
        "static_cat_1_region",
    )
    output = encoder.transform(training)
    assert output.attrs == training.attrs
    pd.testing.assert_frame_equal(output[original.columns], original)
    pd.testing.assert_frame_equal(training, original)
    np.testing.assert_allclose(
        output[list(encoder.feature_names)],
        [
            [-1, 1, 0] if name == "A" else [1, 0, 1]
            for name in training.unique_id
        ],
    )
    transfer = _shop("C", 60, "north", 7).drop(columns="y")
    expected = np.tile([3, 1, 0], (7, 1))
    np.testing.assert_allclose(
        encoder.transform(transfer)[list(encoder.feature_names)], expected
    )
    encoder.categories.clear()
    assert encoder.categories == {"region": ("north", "west")}


def test_forecast_transfer():
    """Fit and forecast through the real global model on an unseen region."""
    training = _train()
    new = _shop("C", 30, "east", 7)
    with pytest.raises(ValueError, match="Unknown category"):
        _fit(training).transform(new)
    encoder = _fit(training, unknown="ignore")
    fitted = forecast.fit_regression(
        encoder.transform(training), horizon=3, static=encoder.feature_names
    )
    late = new.assign(static_at="2026-01-25")
    with pytest.raises(ValueError, match="strictly before"):
        fitted.transfer(encoder.transform(late))
    encoded = encoder.transform(new)
    assert (encoded[list(encoder.feature_names)] == 0).all().all()
    predicted = fitted.transfer(encoded).predict()
    assert predicted.unique_id.tolist() == ["C"] * 3
    assert list(predicted.ds) == list(pd.date_range("2026-02-01", periods=3))
    assert np.isfinite(predicted.prediction).all()


def test_distinct_sources_and_labels():
    """Underscores in labels or source names cannot alias another feature."""
    data = _train().assign(a="b_c", a_b="c", zone=1)
    encoder = fit_static_encoder(
        data, categorical=["a", "a_b", "zone"], unknown="ignore"
    )
    transfer = _shop("C").assign(a="b_c", a_b="new", zone=1)
    result = encoder.transform(transfer)
    assert result.columns.is_unique
    assert result.iloc[0, -3:].tolist() == [1, 0, 1]
    with pytest.raises(ValueError, match="Category type"):
        encoder.transform(transfer.assign(zone="1"))


def test_csv_and_constants(tmp_path):
    """A constant column keeps unit spread and can still change on new IDs."""
    path = tmp_path / "shops.csv"
    _shop("001", 20, "NA").to_csv(path, index=False)
    encoder = _fit(path)
    assert encoder.categories == {"region": ("NA",)}
    assert (encoder.transform(path)["static_num_area"] == 0).all()
    held_out = _shop("002", 23, "NA")
    assert (encoder.transform(held_out)["static_num_area"] == 3).all()
    plain = _fit(path, scale=False)
    assert (plain.transform(held_out)["static_num_area"] == 23).all()


def test_numeric_only():
    """A single unnamed series may use an attribute snapshot without y."""
    data = _shop().drop(columns=["y", "unique_id", "static_at"])
    data["area"] = 0
    encoder = fit_static_encoder(data.iloc[:1], numeric=["area"])
    assert not encoder.categories
    assert (encoder.transform(data)["static_num_area"] == 0).all()


def test_guard_overflow():
    """Invalid scaled values cannot enter a downstream forecaster."""
    tiny = _train().assign(area=lambda rows: rows.area * 1e-200)
    encoder = fit_static_encoder(tiny, numeric=["area"])
    with pytest.raises(ValueError, match="float64"):
        encoder.transform(_shop("C", 1e200))


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"numeric": ["area"], "categorical": ["area"]},
        {"numeric": ["ds"]},
        {"categorical": ["area_at"]},
        {"categorical": [" "]},
        {"numeric": [1]},
        {"numeric": ["area"], "unknown": "learn"},
        {"numeric": ["area"], "scale": "yes"},
    ],
)
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        fit_static_encoder(_train(), **settings)


def test_bare_name():
    with pytest.raises(TypeError):
        fit_static_encoder(_train(), numeric="area")


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda data: data.iloc[0:0], "nonempty"),
        (lambda data: data.drop(columns="ds"), "with ds"),
        (lambda data: data.drop(columns="area"), "numeric column"),
        (lambda data: data.drop(columns="region"), "categorical"),
        (lambda data: data.assign(region=""), "categories"),
        (lambda data: data.assign(area=np.inf), "finite"),
        (lambda data: data.assign(static_num_area=1), "already exist"),
        (lambda data: data.assign(static_cat_0_region=1), "already exist"),
        (lambda data: data.assign(area=data.y), "constant"),
        (lambda data: data.assign(region=data.ds.astype(str)), "constant"),
        (lambda data: data.assign(static_at="2026-01-10"), "strictly"),
        (lambda data: data.assign(static_at=None), "timestamps"),
        (lambda data: pd.concat([data, data]), "Duplicate"),
    ],
)
def test_invalid_rows(change, match):
    data = _train()
    broken = change(data)
    with pytest.raises(ValueError, match=match):
        _fit(broken)
    with pytest.raises(ValueError, match=match):
        _fit(data).transform(broken)


def test_fit_requires_history():
    data = _train()
    with pytest.raises(ValueError, match="observed training"):
        _fit(data.assign(y=np.nan))
    encoder = _fit(data)
    assert encoder.transform(data.assign(y=np.nan)).y.isna().all()


def test_release_and_identity_checks():
    """Check labels, values and publication times even in tolerant mode."""
    encoder = _fit(_train(), unknown="ignore")
    for update in (
        {"area": 30},
        {"region": "new"},
        {"static_at": "2025-12-30"},
    ):
        with pytest.raises(ValueError, match="changed"):
            encoder.transform(_shop().assign(**update))
    with pytest.raises(ValueError, match="Expected static_at"):
        encoder.transform(_shop("C").drop(columns="static_at"))
    equivalent = _shop().assign(static_at="2025-12-30T19:00:00-05:00")
    encoder.transform(equivalent)
    equivalent.loc[0, "static_at"] = "2025-12-01"
    with pytest.raises(ValueError, match="constant"):
        encoder.transform(equivalent)
