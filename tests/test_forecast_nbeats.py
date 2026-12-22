# SPDX-License-Identifier: SUL-1.0
"""Checks N-BEATS basis functions, residuals and model persistence."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _data():
    day = np.arange(40)
    return pd.DataFrame(
        {
            "unique_id": "sensor",
            "ds": pd.date_range("2026-01-01", periods=len(day)),
            "y": day / 10 + np.cos(day * np.pi / 4),
        }
    )


def _recipe(**settings):
    pytest.importorskip("torch")
    return forecast.neural(
        "nbeats",
        context=8,
        block_size=3,
        hidden_size=8,
        epochs=2,
        calendar=False,
        **settings,
    )


def _network(recipe):
    data = _data()
    _, network = recipe.prepare_network(
        data.iloc[:-3], data.iloc[-3:].drop(columns="y"), freq="D"
    )
    return network


def test_interpretable_basis():
    recipe = _recipe(
        generic_architecture=False,
        trend_polynomial_degree=3,
        num_harmonics=2,
        num_blocks=2,
        num_layers=1,
        layer_widths=[7, 11],
    )
    assert recipe.architecture == "nbeats_interpretable"
    assert recipe.layer_widths == (7, 11)
    network = _network(recipe)
    trend = network.trend
    seasonal = network.seasonal
    assert len(trend.coefficients) == len(seasonal.coefficients) == 3
    assert trend.coefficients[0].out_features == 7
    assert seasonal.coefficients[0].out_features == 11
    for field, time in [("past", np.arange(-8, 0)), ("future", np.arange(3))]:
        phase = time * np.pi / 4
        expected = [(time / 8) ** degree for degree in range(4)]
        np.testing.assert_allclose(getattr(trend, field), expected)
        expected = [
            np.ones_like(time),
            np.cos(phase),
            np.sin(phase),
            np.cos(2 * phase),
            np.sin(2 * phase),
        ]
        np.testing.assert_allclose(
            getattr(seasonal, field), expected, atol=1e-6
        )


def test_repeated_blocks_subtract_backcast_and_accumulate_forecast():
    torch = pytest.importorskip("torch")
    network = _network(
        _recipe(
            generic_architecture=False,
            trend_polynomial_degree=0,
            num_harmonics=4,
            num_blocks=4,
        )
    )
    # At the Nyquist frequency the sine term vanishes for integer times.
    assert network.seasonal.past.shape == (8, 8)
    with torch.no_grad():
        layer = network.trend.coefficients[-1]
        layer.weight.zero_()
        layer.bias.copy_(torch.tensor([2.0, 3.0]))
        inputs = torch.arange(8.0)[None, :]
        residual, prediction = network.trend(inputs)
    torch.testing.assert_close(residual, inputs - 8)
    torch.testing.assert_close(prediction, torch.full((1, 3), 12.0))


def test_generic_stacks_use_independent_blocks():
    recipe = _recipe(num_blocks=2, layer_widths=(5, 7), num_layers=4)
    network = _network(recipe)
    assert [b.hidden[0].out_features for b in network.blocks] == [5, 5, 7, 7]
    assert all(len(b.hidden) == 8 for b in network.blocks)
    assert len({id(b.hidden[0].weight) for b in network.blocks}) == 4
    assert len(_network(_recipe(num_stacks=1, layer_widths=4)).blocks) == 1


@pytest.mark.parametrize(
    "options, message",
    [
        ({"num_stacks": 0}, "num_stacks"),
        ({"num_stacks": 5, "num_blocks": 13}, "64"),
        ({"num_blocks": True}, "num_blocks"),
        ({"num_layers": 0}, "num_layers"),
        ({"num_layers": 65}, "num_layers"),
        ({"generic_architecture": 0}, "generic_architecture"),
        ({"num_harmonics": 2}, "interpretable"),
        ({"trend_polynomial_degree": 2}, "interpretable"),
        ({"layer_widths": []}, "layer_widths"),
        ({"layer_widths": (4, 0)}, "layer_widths"),
        ({"num_stacks": 2, "layer_widths": [4]}, "layer_widths"),
    ],
)
def test_generic_validation(options, message):
    with pytest.raises(ValueError, match=message):
        forecast.neural("nbeats", **options)
    expected = "num_layers" if "num_layers" in options else "nbeats"
    with pytest.raises(ValueError, match=expected):
        forecast.neural("gru", **options)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"generic_architecture": True}, "generic_architecture"),
        ({"num_stacks": 1}, "two stacks"),
        ({"trend_polynomial_degree": -1}, "trend_polynomial_degree"),
        ({"trend_polynomial_degree": 0.0}, "trend_polynomial_degree"),
        ({"trend_polynomial_degree": False}, "trend_polynomial_degree"),
        ({"trend_polynomial_degree": 17}, "trend_polynomial_degree"),
        ({"num_harmonics": 5}, "num_harmonics"),
        ({"num_harmonics": 0}, "num_harmonics"),
        ({"layer_widths": (4, 7, 2)}, "layer_widths"),
    ],
)
def test_interpretable_validation(options, message):
    with pytest.raises(ValueError, match=message):
        forecast.neural("nbeats_interpretable", context=8, **options)


@pytest.mark.parametrize(
    "settings",
    [
        {"generic_architecture": True, "num_stacks": 2},
        {
            "generic_architecture": False,
            "trend_polynomial_degree": 1,
            "num_harmonics": 2,
        },
    ],
)
def test_custom_training_and_restore(settings, tmp_path):
    data = _data()
    recipe = _recipe(
        **settings,
        num_blocks=2,
        layer_widths=[8, 9],
        num_layers=1,
        validation_windows=1,
    )
    path = tmp_path / "epochs.npz"
    dataclasses.replace(recipe, epochs=1).fit(data, checkpoint=path)
    with pytest.raises(ValueError, match="checkpoint"):
        dataclasses.replace(recipe, num_blocks=1).fit(
            data, checkpoint=path, resume=True
        )
    resumed = recipe.fit(data, checkpoint=path, resume=True)
    reference = recipe.fit(data)
    assert resumed.training == reference.training
    archive = tmp_path / "frozen.npz"
    resumed.save(archive)
    model = forecast.load_neural(archive)
    assert model.recipe == recipe
    pd.testing.assert_frame_equal(
        model.predict(data, horizon=5),
        reference.predict(data, horizon=5),
        check_exact=True,
    )


@pytest.mark.parametrize("generic", [True, False])
def test_legacy_weights(tmp_path, generic):
    data = _data()
    model = _recipe(generic_architecture=generic).fit(data)
    path = tmp_path / "original.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    metadata = json.loads(arrays["metadata"].item())
    for key in (
        "num_blocks",
        "num_stacks",
        "num_layers",
        "trend_polynomial_degree",
        "num_harmonics",
        "layer_widths",
    ):
        del metadata["recipe"][key]
    np.savez(path, **{**arrays, "metadata": json.dumps(metadata)})
    loaded = forecast.load_neural(path)
    pd.testing.assert_frame_equal(
        loaded.predict(data, horizon=5),
        model.predict(data, horizon=5),
        check_exact=True,
    )
