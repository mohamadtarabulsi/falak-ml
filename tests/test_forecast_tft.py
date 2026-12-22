# SPDX-License-Identifier: SUL-1.0
"""Exercises temporal fusion architecture controls and restoration."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


@pytest.mark.parametrize(
    "name, value",
    [
        ("num_attention_heads", 3),
        ("num_attention_heads", 0),
        ("hidden_continuous_size", -1),
        ("hidden_continuous_size", 1.5),
        ("full_attention", 1),
        ("add_relative_index", 1),
        ("lstm_layers", True),
        ("lstm_layers", 33),
    ],
)
def test_invalid_options(name, value):
    with pytest.raises(ValueError, match=name):
        forecast.neural("tft", **{name: value})


@pytest.mark.parametrize(
    "options",
    [
        {"num_attention_heads": 1},
        {"hidden_continuous_size": 8},
        {"full_attention": False},
        {"add_relative_index": True},
        {"lstm_layers": 1},
    ],
)
def test_tft_only(options):
    with pytest.raises(ValueError, match="tft"):
        forecast.neural("gru", **options)


def _recipe(**options):
    pytest.importorskip("torch")
    return forecast.neural(
        "tft",
        context=8,
        block_size=3,
        hidden_size=8,
        num_attention_heads=2,
        hidden_continuous_size=3,
        lstm_layers=2,
        epochs=2,
        calendar=False,
        **options,
    )


def _daily():
    day = np.arange(33)
    return pd.DataFrame(
        {
            "unique_id": "station",
            "ds": pd.date_range("2026-01-01", periods=len(day)),
            "event": day % 4 == 0,
            "known_at": "2025-12-01",
            "y": day % 7 + (day % 4 == 0) * 2.5 + day / 4,
        }
    ).astype({"event": float})


@pytest.mark.parametrize("full", [False, True])
def test_later_known_input_influences_first_prediction_only_in_full_mode(full):
    """Change one future feature, keeping history and weights fixed."""
    data = _daily()
    model = _recipe(full_attention=full).fit(data, known=["event"])
    future = model.future_frame(data, horizon=3).assign(
        event=0.0, known_at="2026-02-01"
    )
    _, network = model.prepare_network(
        data.drop(columns="known_at"), future.drop(columns="known_at"), freq="D"
    )
    assert network.attend.num_heads == 2
    assert network.encoder.num_layers == network.decoder.num_layers == 2
    assert network.past.slopes.shape == network.future.slopes.shape == (2, 3)
    report = model.report(data, horizon=3, future=future).attention
    later = report.loc[report.key_ds > report.query_ds, "weight"]
    assert len(later) == 3
    assert (later > 0).all() if full else (later == 0).all()
    base = model.predict(data, horizon=3, future=future)
    future.loc[2, "event"] = 1.0
    changed = model.predict(data, horizon=3, future=future)
    difference = abs(changed.prediction - base.prediction)
    assert difference.iloc[-1] > 0
    assert difference.iloc[0] > 0 if full else difference.iloc[0] == 0
    future.loc[2, "known_at"] = "2026-02-05"
    with pytest.raises(ValueError, match="known_at"):
        model.predict(data, horizon=3, future=future)


@pytest.mark.parametrize("context", [1, 8])
def test_relative_positions_include_the_skipped_dates(context):
    """Inspect the inputs to both trained variable-selection layers."""
    torch = pytest.importorskip("torch")
    data = _daily()[["unique_id", "ds", "y"]]
    recipe = dataclasses.replace(
        _recipe(add_relative_index=True, output_chunk_shift=2), context=context
    )
    fitted = recipe.fit(data)
    network = fitted._network  # pylint: disable=protected-access
    channels = []

    def capture(module, inputs):
        assert module in (network.past, network.future)
        channels.append(inputs[0].detach().numpy())

    with (
        network.past.register_forward_pre_hook(capture),
        network.future.register_forward_pre_hook(capture),
    ):
        network(torch.ones(2, context, 1), torch.empty(2, 3, 0))
    scale = max(1, context - 1)
    np.testing.assert_allclose(
        channels[0][0, :, -1], np.arange(context) / scale
    )
    np.testing.assert_allclose(
        channels[1][1, :, 0], (context + 2 + np.arange(3)) / scale
    )
    prediction = fitted.predict(data, horizon=3)
    baseline = dataclasses.replace(recipe, add_relative_index=False)
    plain = baseline.fit(data).predict(data, horizon=3)
    assert np.isfinite(prediction.prediction).all()
    assert not np.allclose(prediction.prediction, plain.prediction)


def test_resumed_and_frozen_quantiles(tmp_path):
    data = _daily()
    recipe = _recipe(
        full_attention=True,
        add_relative_index=True,
        likelihood="quantile",
        quantile_levels=[0.1, 0.5, 0.9],
        validation_windows=2,
    )
    checkpoint = tmp_path / "resume.npz"
    dataclasses.replace(recipe, epochs=1).fit(
        data, known=["event"], checkpoint=checkpoint
    )
    # Check configuration changes, even if all tensor shapes stay the same.
    for altered in (
        dataclasses.replace(recipe, full_attention=False),
        dataclasses.replace(recipe, num_attention_heads=4),
        dataclasses.replace(recipe, add_relative_index=False),
    ):
        with pytest.raises(ValueError, match="checkpoint"):
            altered.fit(
                data, known=["event"], checkpoint=checkpoint, resume=True
            )
    resumed = recipe.fit(
        data, known=["event"], checkpoint=checkpoint, resume=True
    )
    reference = recipe.fit(data, known=["event"])
    assert resumed.training == reference.training
    path = tmp_path / "inference.npz"
    resumed.save(path)
    frozen = forecast.load_neural(path)
    assert frozen.recipe == recipe
    future = frozen.future_frame(data, horizon=5).assign(
        event=0.0, known_at="2026-02-01"
    )
    quantiles = reference.predict_quantiles(data, horizon=5, future=future)
    assert len(quantiles) == 15
    pd.testing.assert_frame_equal(
        frozen.predict_quantiles(data, horizon=5, future=future),
        quantiles,
        check_exact=True,
    )
    result = frozen.report(data, horizon=5, future=future)
    expected = reference.report(data, horizon=5, future=future)
    pd.testing.assert_frame_equal(
        result.attention, expected.attention, check_exact=True
    )
    pd.testing.assert_frame_equal(
        result.selection, expected.selection, check_exact=True
    )
    selection = result.selection
    assert "lead" not in set(selection.feature)
    assert set(selection[selection.feature == "relative_index"].stage) == {
        "encoder",
        "decoder",
    }


def test_old_fusion_archive(tmp_path):
    pytest.importorskip("torch")
    data = _daily()
    old = forecast.neural("tft", context=5, hidden_size=4, epochs=1).fit(data)
    path = tmp_path / "old.npz"
    old.save(path)
    with np.load(path, allow_pickle=False) as archive:
        weights = dict(archive)
    metadata = json.loads(weights["metadata"].item())
    for name in (
        "full_attention",
        "add_relative_index",
        "num_attention_heads",
        "hidden_continuous_size",
        "lstm_layers",
    ):
        del metadata["recipe"][name]
    np.savez(path, **{**weights, "metadata": json.dumps(metadata)})
    loaded = forecast.load_neural(path)
    assert loaded.recipe == old.recipe
    pd.testing.assert_frame_equal(
        loaded.predict(data, horizon=2),
        old.predict(data, horizon=2),
        check_exact=True,
    )
