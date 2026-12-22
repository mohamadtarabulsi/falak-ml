# SPDX-License-Identifier: SUL-1.0
"""Checks causal TCN receptive fields, learned predictions and archives."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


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
        "tcn",
        block_size=3,
        hidden_size=8,
        epochs=2,
        calendar=False,
        **settings,
    )


def _encoder(recipe):
    data = _daily()
    _, network = recipe.prepare_network(
        data.iloc[:-3], data.iloc[-3:].drop(columns="y"), freq="D"
    )
    return getattr(network, "network", network).encoder


@pytest.mark.parametrize(
    "options, reason",
    [
        ({"weight_norm": 1}, "weight_norm"),
        ({"weight_norm": "on"}, "weight_norm"),
        ({"kernel_size": 1}, "kernel_size"),
        ({"kernel_size": 15}, "kernel_size"),
        ({"kernel_size": 3.0}, "kernel_size"),
        ({"dilation_base": 0}, "dilation_base"),
        ({"dilation_base": True}, "dilation_base"),
        ({"dilation_base": 4}, "dilation_base"),
        ({"num_layers": 0}, "num_layers"),
        ({"num_layers": 65}, "num_layers"),
        ({"num_layers": 8}, "padding"),
        ({"dilation_base": 1, "context": 130}, "64 TCN layers"),
    ],
)
def test_temporal_validation(options, reason):
    with pytest.raises(ValueError, match=reason):
        forecast.neural("tcn", **options)
    with pytest.raises(ValueError, match="(?i)tcn"):
        forecast.neural("mlp", **options)


@pytest.mark.parametrize(
    "context, kernel, base, layers, expected",
    [
        (1, None, None, None, [1]),
        (7, None, None, None, [1, 2]),
        (8, None, None, None, [1, 2, 4]),
        (9, 3, 1, None, [1] * 4),
        (10, 3, 3, None, [1, 3, 9]),
        (19, 4, 2, None, [1, 2, 4]),
        (24, 4, 3, 2, [1, 3]),
    ],
)
def test_temporal_filters(context, kernel, base, layers, expected):
    encoder = _encoder(
        _recipe(
            context=context,
            kernel_size=kernel,
            dilation_base=base,
            num_layers=layers,
        )
    )
    assert [layer[1].dilation[0] for layer in encoder.layers] == expected
    for layer, dilation in zip(encoder.layers, expected):
        assert layer[1].kernel_size == (kernel or 3,)
        assert layer[0].padding == (((kernel or 3) - 1) * dilation, 0)


def test_causal_receptive_field():
    torch = pytest.importorskip("torch")
    encoder = _encoder(
        _recipe(context=24, kernel_size=4, dilation_base=3, num_layers=2)
    )
    with torch.no_grad():
        for parameter in encoder.parameters():
            parameter.fill_(0.1)
        inputs = torch.zeros((1, 24, 1))
        output = encoder(inputs)
        inputs[0, 10, 0] = 1
        torch.testing.assert_close(output, encoder(inputs), atol=0, rtol=0)
        inputs[0, 11, 0] = 1
        assert (output < encoder(inputs)).all()
        # A perturbation at the last time cannot affect earlier states.
        state = encoder.project(inputs.transpose(1, 2))
        direct = state.clone()
        direct[:, :, -1] += 1
        for layer in encoder.layers:
            state = state + layer(state)
            direct = direct + layer(direct)
            torch.testing.assert_close(state[:, :, :-1], direct[:, :, :-1])


@pytest.mark.parametrize("weight_norm", [None, True])
def test_temporal_training_and_restore(tmp_path, weight_norm):
    data = _daily()
    recipe = _recipe(
        context=14,
        weight_norm=weight_norm,
        kernel_size=4,
        dilation_base=3,
        num_layers=3,
        validation_windows=1,
    )
    path = tmp_path / "epochs.npz"
    dataclasses.replace(recipe, epochs=1).fit(data, checkpoint=path)
    with pytest.raises(ValueError, match="checkpoint"):
        dataclasses.replace(recipe, dilation_base=2).fit(
            data, checkpoint=path, resume=True
        )
    with pytest.raises(ValueError, match="checkpoint"):
        dataclasses.replace(recipe, weight_norm=not weight_norm).fit(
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
        model.predict(data, horizon=8),
        reference.predict(data, horizon=8),
        check_exact=True,
    )


def test_temporal_legacy_weights(tmp_path):
    data = _daily()
    model = _recipe().fit(data)
    path = tmp_path / "original.npz"
    model.save(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    metadata = json.loads(arrays["metadata"].item())
    for key in ("kernel_size", "dilation_base", "num_layers", "weight_norm"):
        del metadata["recipe"][key]
    np.savez(path, **{**arrays, "metadata": json.dumps(metadata)})
    loaded = forecast.load_neural(path)
    pd.testing.assert_frame_equal(
        loaded.predict(data, horizon=5),
        model.predict(data, horizon=5),
        check_exact=True,
    )


def test_normalized_filters_and_update(tmp_path):
    """The magnitude and direction are trainable across archive reloads."""
    torch = pytest.importorskip("torch")
    data = _daily()
    recipe = _recipe(weight_norm=True, likelihood="gaussian")
    path = tmp_path / "normalized.npz"
    recipe.fit(data.iloc[:-9]).save(path)
    parent = forecast.load_neural(path)
    original = parent.predict(data, horizon=4)
    child = parent.fine_tune(data.iloc[:-3], new_only=True, epochs=1)
    updated = child.predict(data, horizon=4)
    assert not np.allclose(original.prediction, updated.prediction)
    pd.testing.assert_frame_equal(parent.predict(data, horizon=4), original)
    initial, trained = _encoder(parent), _encoder(child)
    assert not torch.nn.utils.parametrize.is_parametrized(trained.project)
    for before, after in zip(initial.layers, trained.layers):
        first = before[1].parametrizations.weight
        second = after[1].parametrizations.weight
        assert not torch.equal(first.original0, second.original0)
        assert not torch.equal(first.original1, second.original1)
        direction = second.original1
        norm = torch.linalg.vector_norm(direction, dim=(1, 2), keepdim=True)
        torch.testing.assert_close(
            after[1].weight, second.original0 * direction / norm
        )
    child.save(path)
    restored = forecast.load_neural(path)
    kwargs = dict(horizon=5, num_samples=7, seed=24)
    pd.testing.assert_frame_equal(
        child.predict_samples(data, **kwargs),
        restored.predict_samples(data, **kwargs),
        check_exact=True,
    )


def test_normalized_joint_model(tmp_path):
    pytest.importorskip("torch")
    data = _daily()
    panel = pd.concat([data, data.assign(unique_id="other", y=-data.y)])
    model = forecast.joint_neural(
        "tcn", epochs=1, context=8, weight_norm=True
    ).fit(panel)
    path = tmp_path / "joint.npz"
    model.save(path)
    pd.testing.assert_frame_equal(
        forecast.load_joint_neural(path).predict(panel, horizon=4),
        model.predict(panel, horizon=4),
        check_exact=True,
    )


def test_normalized_onnx(tmp_path):
    for module in ("torch", "onnx", "onnxscript", "onnxruntime"):
        pytest.importorskip(module)
    data = _daily()
    fitted = _recipe(weight_norm=True).fit(data)
    path = tmp_path / "forecast.onnx"
    forecast.export_onnx(fitted, path, horizon=4)
    pd.testing.assert_frame_equal(
        forecast.load_onnx(path).predict(data),
        fitted.predict(data, horizon=4),
        rtol=1e-4,
        atol=1e-5,
    )
