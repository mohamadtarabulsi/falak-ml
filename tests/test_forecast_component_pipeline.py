# SPDX-License-Identifier: SUL-1.0
"""Check chained preprocessing and forecast reconstruction on real calendars."""

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

from falak_ml import forecast

_DATES = pd.date_range("2022-02-01", periods=60)
_LABELS = ("north", "south")


def _source(draws=1):
    values = np.random.default_rng(31).normal(size=(60, 2, draws))
    return forecast.Components(values, dates=_DATES, components=_LABELS)


@pytest.mark.parametrize("draws", [1, 4])
@pytest.mark.parametrize("lag", [1, 7, 14])
def test_differences_and_scaled_paths(draws, lag):
    """Compare each stage against array arithmetic on the full observed path."""
    source = _source(draws)
    fit = forecast.fit_component_pipeline(
        source, (1, lag, "standard"), origin=_DATES[40]
    )
    assert isinstance(fit, forecast.ComponentPipeline)
    delta = np.diff(source.to_array(), axis=0)
    delta = delta[lag:] - delta[:-lag]
    length = 40 - lag - 1
    mean = delta[:length].mean(axis=(0, 2), keepdims=True)
    std = delta[:length].std(axis=(0, 2), keepdims=True)
    expected = (delta - mean) / std
    np.testing.assert_allclose(fit.training.to_array(), expected[:length])
    restored = fit.inverse_transform(fit.training)
    np.testing.assert_allclose(restored.to_array(), source.to_array()[:40])
    assert restored.dates.equals(_DATES[:40])
    future = source.select(start=_DATES[40])
    scaled = fit.transform_future(future)
    np.testing.assert_allclose(scaled.to_array(), expected[length:])
    np.testing.assert_allclose(
        fit.inverse_transform(scaled).to_array(), future.to_array(), atol=1e-12
    )


def test_broadcast_stochastic_extension_with_reordered_components():
    """A single history anchors all new samples, keyed by label and date."""
    fit = forecast.fit_component_pipeline(
        _source(),
        (
            {"transformer": PCA(whiten=True), "joint": True},
            7,
            {"transformer": "robust", "components": ["north"]},
            1,
        ),
        origin=_DATES[40],
    )
    labels = _LABELS[::-1]
    static = pd.DataFrame({"zone": [4, 3]}, index=labels)
    future = forecast.Components(
        _source(120).to_array()[40:],
        dates=_DATES[40:],
        components=labels,
        static=static,
    )
    transformed = fit.transform_future(future)
    actual = fit.inverse_transform(transformed)
    assert actual.components == labels
    pd.testing.assert_frame_equal(actual.static, future.static)
    np.testing.assert_allclose(actual.to_array(), future.to_array(), atol=1e-12)
    reordered = fit.transform_future(future.select(components=_LABELS))
    np.testing.assert_allclose(
        reordered.to_array(), transformed.to_array()[:, ::-1, :], atol=1e-12
    )


def test_publication_hole_stops_training_and_requires_bridge():
    values = _source().to_array()
    releases = np.repeat(_DATES.to_numpy()[:, None], 2, axis=1)
    releases[31, 1] = _DATES[40]

    def fit_data():
        source = forecast.Components(
            values, dates=_DATES, components=_LABELS, available_at=releases
        )
        return forecast.fit_component_pipeline(
            source, ("minmax", 7), origin=_DATES[40]
        )

    before = fit_data()
    assert before.training.dates.equals(_DATES[7:31])
    values[31:] += 1000
    after = fit_data()
    np.testing.assert_array_equal(
        before.training.to_array(), after.training.to_array()
    )
    with pytest.raises(ValueError, match="consecutive dates"):
        after.inverse_transform(_source().select(start=_DATES[40]))
    bridge = _source().select(start=_DATES[31])
    np.testing.assert_array_equal(
        before.inverse_transform(bridge).to_array(),
        after.inverse_transform(bridge).to_array(),
    )


def test_interleaved_dependencies_at_lag_two():
    fit = forecast.fit_component_pipeline(_source(), (2,), origin=_DATES[54])
    releases = np.repeat(_DATES[54:].to_numpy()[:, None], 2, axis=1)
    releases[0, 0] = _DATES[59]
    scenarios = forecast.Components(
        np.ones((6, 2, 3)),
        dates=_DATES[54:],
        components=_LABELS,
        available_at=releases,
    )
    restored = fit.inverse_transform(scenarios)
    starts = _source().to_array()[52:54]
    expected = (
        np.tile(starts, (3, 1, 3)) + np.array([1, 1, 2, 2, 3, 3])[:, None, None]
    )
    np.testing.assert_allclose(restored.to_array(), expected)
    releases[::2, 0] = _DATES[59]
    np.testing.assert_array_equal(restored.available_at.to_numpy(), releases)


def test_month_starts_and_implicit_publication():
    dates = pd.date_range("2022-01-01", periods=60, freq="MS")
    source = forecast.Components(
        _source().to_array(), dates=dates, components=_LABELS
    )
    fit = forecast.fit_component_pipeline(
        source, (12,), origin="2025-01-14T00:00:00Z", freq="MS"
    )
    assert fit.training.dates.equals(dates[12:36])
    assert fit.training.available_at.iloc[-1, 0] == dates[36] - pd.Timedelta(1)
    with pytest.raises(ValueError, match="regular dates"):
        forecast.fit_component_pipeline(source, (1,), origin=dates[10])


@pytest.mark.parametrize(
    "steps",
    [
        (),
        "standard",
        (1.5,),
        (0,),
        (True,),
        (50,),
        (25, 20),
        ({},),
        ({"transformer": "standard", "unknown": False},),
    ],
)
def test_invalid_steps(steps):
    with pytest.raises(ValueError):
        forecast.fit_component_pipeline(_source(), steps, origin=_DATES[40])


def test_input_validation():
    source = _source(2)
    with pytest.raises(ValueError, match="released prefix"):
        forecast.fit_component_pipeline(source, (1,), origin=_DATES[0])
    fit = forecast.fit_component_pipeline(source, (7,), origin=_DATES[40])
    with pytest.raises(ValueError, match="matching draws"):
        fit.inverse_transform(_source().select(start=_DATES[40]))
    with pytest.raises(ValueError, match="component labels"):
        fit.transform_future(
            source.select(start=_DATES[40], components=["north"])
        )
    with pytest.raises(ValueError, match="consecutive dates"):
        fit.transform_future(source.select(start=_DATES[39]))
