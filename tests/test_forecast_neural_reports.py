# SPDX-License-Identifier: SUL-1.0
"""Checks trained attention traces against dates, masks and model weights."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

torch = pytest.importorskip("torch")


def _data():
    dates = pd.date_range("2023-01-01", periods=24)
    return pd.DataFrame(
        {
            "ds": [*dates, *dates],
            "unique_id": ["north"] * 24 + ["south"] * 24,
            "y": np.arange(48, dtype=float) + 5,
            "orders": np.arange(48) % 3,
            "event": np.arange(48) % 2,
            "known_at": "2022-12-20",
            "type": ["campus"] * 24 + ["suburb"] * 24,
            "size": [100] * 24 + [30] * 24,
        }
    )


def _fit(architecture, data, **settings):
    return forecast.neural(
        architecture,
        epochs=1,
        context=13,
        block_size=2,
        hidden_size=4,
        **settings,
    ).fit(
        data,
        known=["event"],
        static=["size"],
        past=["orders"],
        categorical=["type"],
    )


def _check_sum(table, keys):
    assert table["weight"].between(0, 1).all()
    np.testing.assert_allclose(
        table.groupby(["unique_id", "block_start", *keys]).weight.sum(),
        1.0,
        atol=1e-6,
    )


@pytest.mark.parametrize("family", [None, "gaussian"])
def test_tft_reports_released_bridges(tmp_path, family):
    data = _data().iloc[:-3]
    model = _fit("tft", data, likelihood=family)
    future = model.future_frame(data, horizon=3).assign(
        known_at="2023-01-24", event=0
    )
    baseline = model.predict(data, horizon=3, future=future)
    result = model.report(data, horizon=3, future=future)
    attention = result.attention
    assert attention.origin.dt.day.eq(25).all()
    assert attention.query_ds.dt.day.max() == 27
    assert attention.groupby("unique_id").query_ds.min().dt.day.to_dict() == {
        "north": 25,
        "south": 22,
    }
    _check_sum(attention, ["query_ds"])
    masked = attention[attention.key_ds > attention.query_ds]
    assert len(masked) == 4
    assert masked.weight.eq(0).all()
    selection = result.selection
    _check_sum(selection, ["stage", "ds"])
    assert set(selection.feature) == {
        "y",
        "lead",
        "known:event",
        "past:orders",
        "static:size",
        "category:'type'='campus'",
        "category:'type'='suburb'",
        "observed_mask",
        "calendar:day_sin",
        "calendar:week_sin",
        "calendar:year_sin",
        "calendar:day_cos",
        "calendar:week_cos",
        "calendar:year_cos",
        "calendar:weekend",
    }
    encoder = selection.stage == "encoder"
    assert (selection.ds < selection.block_start).equals(encoder)
    assert set(selection[encoder].feature) - set(
        selection[~encoder].feature
    ) == {"y"}
    # Weights must come from the trained network without persisting hooks.
    path = tmp_path / "fusion.npz"
    model.save(path)
    replay = forecast.load_neural(path).report(data, horizon=3, future=future)
    pd.testing.assert_frame_equal(replay.attention, result.attention)
    pd.testing.assert_frame_equal(replay.selection, result.selection)
    pd.testing.assert_frame_equal(
        model.predict(data, horizon=3, future=future), baseline
    )
    with pytest.raises(ValueError, match="known_at"):
        model.report(
            data, horizon=3, future=future.assign(known_at="2023-01-25")
        )


@pytest.mark.parametrize("arch", ["transformer", "patchtst", "tft"])
def test_conditional_attention(arch):
    data = _data()
    model = _fit(
        arch,
        data,
        likelihood="quantile",
        quantile_levels=(0.8, 0.5),
        calendar=False,
    )
    future = model.future_frame(data, horizon=3).assign(
        known_at="2023-01-24", event=0
    )
    result = model.report(data, horizon=3, future=future)
    weights = result.attention
    assert set(weights.condition) == {0.5, 0.8}
    assert set(weights.unique_id) == {"north", "south"}
    assert result.selection.empty == (arch != "tft")
    keys = ["condition", "query_ds"]
    if arch == "patchtst":
        keys.append("channel")
        assert set(weights.channel) == {
            "y",
            "known:event",
            "past:orders",
            "static:size",
            "probability",
            "observed_mask",
            "category:'type'='campus'",
            "category:'type'='suburb'",
        }
        # Context length 13, stride 2, patch width 4, one padded timestep.
        first = weights[weights.block_start.dt.day == 25]
        assert set(first.key_start.dt.day) == {12, 14, 16, 18, 20, 22}
        assert set(first.key_ds.dt.day) == {15, 17, 19, 21, 23, 24}
        assert (weights.query_ds < weights.block_start).all()
    elif arch == "transformer":
        assert (weights.key_ds < weights.block_start).all()
        assert len(weights) == 2 * 2 * 3 * 13
    else:
        assert "probability" in set(result.selection.feature)
        _check_sum(result.selection, ["stage", "condition", "ds"])
    _check_sum(weights, keys)


def test_selection_uses_learned_scores():
    # pylint: disable=protected-access
    """A known set of decoder logits determines the actual emitted weights."""
    data = _data()
    model = _fit("tft", data, calendar=False)
    with torch.no_grad():
        logits = model._network.future.weights[-2]
        logits.weight.fill_(0)
        logits.bias.fill_(0)
        logits.bias[1] = np.log(2)
    future = model.future_frame(data, horizon=1).assign(
        known_at="2023-01-24", event=0
    )
    table = model.report(data, horizon=1, future=future).selection
    decoder = table[table.stage == "decoder"]
    expected = np.where(decoder.feature == "known:event", 2 / 8, 1 / 8)
    np.testing.assert_allclose(decoder.weight, expected, atol=1e-6)


def test_unsupported_architecture():
    data = _data()
    with pytest.raises(ValueError, match="Reports require"):
        _fit("gru", data).report(data, horizon=2)
