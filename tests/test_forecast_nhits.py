# SPDX-License-Identifier: SUL-1.0
"""Checks N-HiTS residual resolutions, training and archive compatibility."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


@pytest.mark.parametrize(
    "options, reason",
    [
        ({"pooling_kernel_sizes": []}, "pooling_kernel_sizes"),
        ({"pooling_kernel_sizes": [[2], []]}, "pooling_kernel_sizes"),
        ({"pooling_kernel_sizes": [[2], 3]}, "pooling_kernel_sizes"),
        ({"pooling_kernel_sizes": [15]}, "context"),
        ({"pooling_kernel_sizes": [1] * 65}, "64 blocks"),
        ({"n_freq_downsample": [0, 1]}, "n_freq_downsample"),
        ({"n_freq_downsample": [3.0, 1]}, "n_freq_downsample"),
        ({"n_freq_downsample": [True, 1]}, "n_freq_downsample"),
        ({"n_freq_downsample": [4, 2]}, "end in 1"),
        ({"n_freq_downsample": [1], "pooling_kernel_sizes": [1, 1]}, "equal"),
        ({"max_pool": 0}, "max_pool"),
    ],
)
def test_multirate_validation(options, reason):
    with pytest.raises(ValueError, match=reason):
        forecast.neural("nhits", **options)
    with pytest.raises(ValueError, match="nhits"):
        forecast.neural("nbeats", **options)


def _daily():
    day = np.arange(45)
    return pd.DataFrame(
        {
            "unique_id": "sensor",
            "ds": pd.date_range("2026-01-01", periods=len(day)),
            "y": np.cos(day / 5) + day % 7,
        }
    )


def _recipe(**settings):
    pytest.importorskip("torch")
    return forecast.neural(
        "nhits",
        context=8,
        block_size=5,
        hidden_size=8,
        epochs=2,
        calendar=False,
        **settings,
    )


@pytest.mark.parametrize(
    "options, shapes",
    [
        ({}, [(2, 8, 2), (4, 8, 3), (8, 8, 5)]),
        ({"pooling_kernel_sizes": (3, 2)}, [(3, 8, 5), (4, 8, 5)]),
        ({"n_freq_downsample": [9, 1]}, [(8, 1, 1), (8, 8, 5)]),
    ],
)
def test_independent_resolutions(options, shapes):
    data = _daily()
    recipe = _recipe(**options)
    _, network = recipe.prepare_network(
        data.iloc[:-5], data.iloc[-5:].drop(columns="y"), freq="D"
    )
    assert [
        (
            block.hidden[0].in_features,
            block.backcast.out_features,
            block.forecast.out_features,
        )
        for block in network.blocks
    ] == shapes


@pytest.mark.parametrize("maximum", [True, False])
def test_block_interpolation_and_pooling(maximum):
    torch = pytest.importorskip("torch")
    data = _daily()
    recipe = _recipe(
        pooling_kernel_sizes=[[3, 2], [1]],
        n_freq_downsample=[[3, 2], [1]],
        max_pool=maximum,
    )
    assert recipe.pooling_kernel_sizes == (3, 2, 1)
    _, network = recipe.prepare_network(
        data.iloc[:-5], data.iloc[-5:].drop(columns="y"), freq="D"
    )
    block = network.blocks[0]
    inputs = torch.arange(1.0, 9.0)[None, :]
    pooled = block.pool(inputs[:, None]).squeeze(1)
    expected = [3.0, 6.0, 8.0] if maximum else [2.0, 5.0, 7.5]
    torch.testing.assert_close(pooled, torch.tensor([expected]))
    with torch.no_grad():
        block.backcast.weight.zero_()
        block.backcast.bias.copy_(torch.tensor([1.0, 2.0, 3.0]))
        block.forecast.weight.zero_()
        block.forecast.bias.copy_(torch.tensor([0.0, 10.0]))
        residual, direct = block(inputs)
    torch.testing.assert_close(
        direct, torch.tensor([[0.0, 1.0, 5.0, 9.0, 10.0]])
    )
    expected = np.interp(
        (np.arange(8) + 0.5) * 3 / 8 - 0.5, [0, 1, 2], [1, 2, 3]
    )
    np.testing.assert_allclose((inputs - residual)[0], expected)


@pytest.mark.parametrize(
    "options, reason",
    [
        ({"layer_widths": [6, 5]}, "one width per"),
        ({"layer_widths": [4, 0, 8]}, "layer_widths"),
        ({"layer_widths": [8, 8], "n_freq_downsample": [1]}, "one width"),
        ({"num_stacks": 3}, "N-HiTS"),
        ({"num_blocks": 2}, "N-HiTS"),
        ({"num_layers": False}, "num_layers"),
        ({"num_layers": 65}, "num_layers"),
    ],
)
def test_block_settings_validation(options, reason):
    with pytest.raises(ValueError, match=reason):
        forecast.neural("nhits", **options)


@pytest.mark.parametrize("widths, expected", [(4, [4, 4]), ([5, 9], [5, 9])])
def test_hidden_widths_and_depth_change_trained_forecasts(widths, expected):
    data = _daily()
    baseline = _recipe(pooling_kernel_sizes=(3, 1)).fit(data)
    model = _recipe(
        pooling_kernel_sizes=(3, 1), layer_widths=widths, num_layers=2
    ).fit(data)
    future = model.future_frame(data, horizon=7)
    _, network = model.prepare_network(data, future, freq="D")
    assert [
        block.hidden[0].out_features for block in network.blocks
    ] == expected
    assert all(len(block.hidden) == 4 for block in network.blocks)
    forecast_values = model.predict(data, horizon=7).prediction
    assert np.isfinite(forecast_values).all()
    assert not np.allclose(
        forecast_values, baseline.predict(data, horizon=7).prediction
    )


def test_equivalent_defaults_preserve_predictions():
    data = _daily()
    original = _recipe().fit(data).predict(data, horizon=7)
    explicit = _recipe(layer_widths=(8, 8, 8), num_layers=3).fit(data)
    pd.testing.assert_frame_equal(
        original, explicit.predict(data, horizon=7), check_exact=True
    )


def test_multirate_resume_and_restore(tmp_path):
    data = _daily()
    recipe = _recipe(
        pooling_kernel_sizes=[[3, 2], [1]],
        n_freq_downsample=(4, 2, 1),
        max_pool=False,
        layer_widths=[6, 5, 9],
        num_layers=2,
        validation_windows=1,
        likelihood="quantile",
        quantile_levels=(0.1, 0.5, 0.9),
    )
    path = tmp_path / "epochs.npz"
    dataclasses.replace(recipe, epochs=1).fit(data, checkpoint=path)
    with pytest.raises(ValueError, match="checkpoint"):
        dataclasses.replace(recipe, max_pool=True).fit(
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
        model.predict_quantiles(data, horizon=8),
        reference.predict_quantiles(data, horizon=8),
        check_exact=True,
    )


def test_legacy_multirate_weights(tmp_path):
    data = _daily()
    model = _recipe().fit(data)
    path = tmp_path / "original.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    metadata = json.loads(arrays["metadata"].item())
    for key in ("pooling_kernel_sizes", "n_freq_downsample", "max_pool"):
        del metadata["recipe"][key]
    np.savez(path, **{**arrays, "metadata": json.dumps(metadata)})
    loaded = forecast.load_neural(path)
    pd.testing.assert_frame_equal(
        loaded.predict(data, horizon=7),
        model.predict(data, horizon=7),
        check_exact=True,
    )
