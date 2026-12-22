# SPDX-License-Identifier: SUL-1.0
"""Fits and restores user-provided Transformer modules."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

torch = pytest.importorskip("torch")


def _data():
    steps = np.arange(24)
    return pd.DataFrame(
        {
            "unique_id": "shop",
            "ds": pd.date_range("2026-01-01", periods=len(steps)),
            "event": (steps % 3 == 0).astype(float),
            "known_at": "2025-12-01",
            "y": np.sin(steps / 2) + steps * 0.15,
        }
    )


def _encoder(width):
    return torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.Tanh())


def _decoder(width):
    return torch.nn.TransformerDecoderLayer(
        width, 1, dim_feedforward=2 * width, batch_first=True, dropout=0.0
    )


def _recipe(**kwargs):
    return forecast.neural(
        "transformer",
        context=6,
        block_size=3,
        hidden_size=4,
        epochs=1,
        **kwargs,
    )


@pytest.mark.parametrize(
    "blocks",
    [
        {"custom_encoder": _encoder},
        {"custom_decoder": _decoder},
        {"custom_encoder": _encoder, "custom_decoder": _decoder},
    ],
)
def test_round_trip_and_mask(tmp_path, blocks):
    """Loaded forecasts preserve weights, covariates and the causal mask."""
    data = _data()
    trained = _recipe(**blocks).fit(data, known=["event"])
    future = trained.future_frame(data, horizon=3).assign(
        event=0.0, known_at="2026-01-01"
    )
    baseline = trained.predict(data, horizon=3, future=future)
    path = tmp_path / "network.npz"
    trained.save(path)
    with np.load(path, allow_pickle=False) as arrays:
        recipe = json.loads(arrays["metadata"].item())["recipe"]
        for name, factory in blocks.items():
            assert recipe[name] == f"{__name__}.{factory.__name__}"
        assert all(not arrays[key].dtype.hasobject for key in arrays)
    with pytest.raises(LookupError, match="Supply the original"):
        forecast.load_neural(path)
    with pytest.raises(LookupError, match="custom_encoder"):
        forecast.load_neural(path, custom_encoder=_decoder)
    loaded = forecast.load_neural(path, **blocks)
    pd.testing.assert_frame_equal(
        baseline,
        loaded.predict(data, horizon=3, future=future),
        check_exact=True,
    )
    if "custom_decoder" in blocks:
        with pytest.raises(ValueError, match="built-in decoder"):
            loaded.report(data, horizon=3, future=future)
    else:
        assert len(loaded.report(data, horizon=3, future=future).attention)
    future.loc[2, "event"] = 1
    variant = loaded.predict(data, horizon=3, future=future)
    np.testing.assert_array_equal(
        baseline.prediction.iloc[:2], variant.prediction.iloc[:2]
    )
    assert baseline.prediction.iloc[-1] != variant.prediction.iloc[-1]


def test_gradients_and_fine_tuning(tmp_path):
    """Both custom blocks learn during transfer, including after reload."""
    data = _data().drop(columns=["event", "known_at"])
    recipe = _recipe(custom_encoder=_encoder, custom_decoder=_decoder)
    path = tmp_path / "baseline.npz"
    recipe.fit(data.head(18)).save(path)
    parent = forecast.load_neural(
        path, custom_encoder=_encoder, custom_decoder=_decoder
    )
    targets = [
        name
        for name in parent.parameter_names
        if "encode.0.weight" in name or "custom_decoder.linear2.weight" in name
    ]
    assert len(targets) == 2
    before = parent.predict(data, horizon=3)
    updated = parent.fine_tune(
        data, new_only=True, parameters={"unfreeze": targets}
    )
    pd.testing.assert_frame_equal(before, parent.predict(data, horizon=3))
    assert not before.equals(updated.predict(data, horizon=3))
    # pylint: disable=protected-access
    left = parent._network.state_dict()
    right = updated._network.state_dict()
    changed = [
        name for name in left if not torch.equal(left[name], right[name])
    ]
    assert changed == targets


def _narrow(width):
    return torch.nn.Linear(width, width - 1)


def _wrong_type(width):
    return width


def _extra_buffer(width):
    module = torch.nn.Linear(width, width)
    module.register_buffer("x", torch.ones(1), persistent=False)
    return module


@pytest.mark.parametrize(
    "factory, error, message",
    [
        (_wrong_type, TypeError, "torch.nn.Module"),
        (_narrow, ValueError, "preserve shape"),
        (_extra_buffer, ValueError, "persistent float32"),
    ],
)
def test_incompatible_outputs(factory, error, message):
    with pytest.raises(error, match=message):
        _recipe(custom_encoder=factory).fit(_data()[["unique_id", "ds", "y"]])


def test_configuration():
    with pytest.raises(ValueError, match="require transformer"):
        forecast.neural("gru", custom_encoder=_encoder)
    with pytest.raises(ValueError, match="layer counts"):
        _recipe(custom_decoder=_decoder, num_decoder_layers=2)
    with pytest.raises(ValueError, match="normalization"):
        _recipe(
            custom_encoder=_encoder,
            custom_decoder=_decoder,
            norm_type="rmsnorm",
        )
    with pytest.raises(ValueError, match="named function"):
        _recipe(custom_decoder=lambda width: width)


def test_unsupported_exports(tmp_path):
    data = _data()[["unique_id", "ds", "y"]]
    recipe = _recipe(custom_encoder=_encoder)
    with pytest.raises(ValueError, match="built-in Transformer"):
        forecast.export_onnx(recipe.fit(data), tmp_path / "m.onnx", horizon=3)
    predictor = forecast.Predictor(3).fit(data, {"custom": recipe}, windows=2)
    with pytest.raises(ValueError, match="FittedNeural.save"):
        predictor.save(tmp_path / "predictor", data_only=True)
    predictor.save(tmp_path / "predictor")
    loaded = forecast.Predictor.load(tmp_path / "predictor", trusted=True)
    pd.testing.assert_frame_equal(loaded.predict(), predictor.predict())


def test_training_checkpoint(tmp_path):
    """Interrupted training resumes only with the original custom blocks."""
    data = _data()[["unique_id", "ds", "y"]]
    recipe = _recipe(custom_encoder=_encoder, custom_decoder=_decoder)
    path = tmp_path / "partial.npz"
    recipe.fit(data, checkpoint=path)
    with pytest.raises(ValueError, match="Changed: custom_encoder"):
        _recipe(custom_decoder=_decoder).fit(data, checkpoint=path, resume=True)
    longer = dataclasses.replace(recipe, epochs=2)
    resumed = longer.fit(data, checkpoint=path, resume=True)
    uninterrupted = longer.fit(data)
    pd.testing.assert_frame_equal(
        resumed.predict(data, horizon=3),
        uninterrupted.predict(data, horizon=3),
        check_exact=True,
    )
