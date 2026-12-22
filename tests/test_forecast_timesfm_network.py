# SPDX-License-Identifier: SUL-1.0
"""Checks every forecast against the built-in TimesFM network, offline."""

import pathlib
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import panel
from falak_ml.forecast import timesfm

_TORCH = pytest.importorskip("torch")
_PROVIDER = pytest.importorskip("transformers", minversion="5.27.1")


@pytest.fixture(name="network")
def _network(tmp_path: pathlib.Path):
    """Persists one tiny network for both Falak and reference inference."""
    config = _PROVIDER.TimesFm2_5Config(
        context_length=24,
        horizon_length=8,
        output_quantile_len=8,
        patch_length=4,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=1,
    )
    with _TORCH.random.fork_rng(devices=[]):
        _TORCH.default_generator.manual_seed(1)
        model = _PROVIDER.TimesFm2_5ModelForPrediction(config).eval()
        model.save_pretrained(tmp_path)
    return model


def _rows(count: int) -> pd.DataFrame:
    """Provides two series and a known feature the model must ignore."""
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["one", "two"], count),
            "ds": np.tile(pd.date_range("2021", periods=count, freq="MS"), 2),
            "y": np.arange(2 * count, dtype=float),
            "price": np.sin(np.arange(2 * count)),
        }
    )


@pytest.mark.parametrize("count,context", [(1, 4), (9, 12), (31, 24)])
def test_provider_parity(
    tmp_path: pathlib.Path, network, count: int, context: int
) -> None:
    """Checks short, padded and truncated histories on a shuffled grid."""
    data = _rows(count + 3)
    future = data.groupby("unique_id").tail(3)
    history = data.drop(future.index)
    future = future.drop(columns="y").iloc[::-1]
    values = history.y.to_numpy(np.float32).reshape(2, count)
    with _TORCH.inference_mode():
        direct = network(
            past_values=[_TORCH.from_numpy(row) for row in values],
            forecast_context_len=context,
        )
    expected = direct.full_predictions[:, :3, [9, 1, 5]].numpy()
    points = direct.mean_predictions[:, :3].numpy()
    history = history.sample(frac=1, random_state=36)
    levels = [0.9, 0.1, 0.5]
    forecast = timesfm.timesfm_quantiles(tmp_path, quantiles=levels)
    state = _TORCH.random.get_rng_state()
    result = forecast(history, future, freq="MS")
    pd.testing.assert_frame_equal(
        result, forecast(history, future.assign(price=0), freq="MS")
    )
    actual = timesfm.timesfm_model(tmp_path)(history, future, freq="MS")
    assert _TORCH.equal(state, _TORCH.random.get_rng_state())
    keys = ["unique_id", "ds"]
    pd.testing.assert_frame_equal(actual[keys], future[keys])
    pd.testing.assert_frame_equal(
        result[keys],
        future[keys].iloc[np.repeat(np.arange(6), 3)].reset_index(drop=True),
    )
    assert result["quantile"].tolist() == levels * 6
    np.testing.assert_allclose(
        result.prediction, expected.reshape(6, 3)[::-1].ravel()
    )
    np.testing.assert_allclose(actual.prediction, points.ravel()[::-1])


def test_per_series_clipping(tmp_path: pathlib.Path, network) -> None:
    """A signed neighbor cannot turn off clipping for a nonnegative series."""
    values = np.zeros((2, 24), dtype=np.float32)
    values[:, 0] = [10, -10]
    plan = panel.prepare(_rows(24).assign(y=values.ravel()), freq="MS")
    history, future = plan.window(plan.next_date, horizon=8)
    levels = [index / 10 for index in range(1, 10)]
    with _TORCH.inference_mode():
        expected = np.stack(
            [
                network(past_values=[_TORCH.from_numpy(row)])
                .full_predictions[0, :, 1:]
                .numpy()
                for row in values
            ]
        )
    for size in (1, 2):
        forecast = timesfm.timesfm_quantiles(
            tmp_path, quantiles=levels, batch_size=size
        )
        actual = forecast(history, future, freq="MS")
        np.testing.assert_allclose(
            actual.prediction, expected.ravel(), atol=1e-5
        )
    unclipped = timesfm.timesfm_quantiles(
        tmp_path, quantiles=levels, truncate_negative=False
    )(history, future, freq="MS")
    assert (unclipped[unclipped.unique_id == "one"].prediction < 0).any()


def test_reporting_delay(tmp_path: pathlib.Path, network) -> None:
    """Counts unreleased steps against the checkpoint's direct horizon."""
    data = _rows(12)
    data["available_at"] = data.ds + pd.offsets.MonthBegin(2)
    plan = panel.prepare(data, freq="MS")
    forecast = timesfm.timesfm_model(tmp_path)
    with pytest.raises(ValueError, match="reporting delay"):
        forecast(*plan.window(plan.next_date, horizon=7), freq="MS")
    history, future = plan.window(plan.next_date, horizon=6)
    assert len(future) == 16
    assert len(forecast(history, future, freq="MS")) == 16
    invalid = timesfm.timesfm_quantiles(tmp_path, quantiles=(0.95,))
    with pytest.raises(ValueError, match="Choose quantiles"):
        invalid(history, future, freq="MS")
    with pytest.raises(ValueError, match="float32"):
        forecast(history.assign(y=1e100), future, freq="MS")
    with mock.patch.object(
        _PROVIDER.TimesFm2_5ModelForPrediction,
        "from_pretrained",
        return_value=(network, {}),
    ):
        network.config.context_length = 23
        with pytest.raises(ValueError, match="patches"):
            timesfm.timesfm_model(tmp_path)(history, future, freq="MS")


def test_invalid_output(tmp_path: pathlib.Path, network) -> None:
    """Rejects malformed and non-finite outputs before publishing a frame."""
    plan = panel.prepare(_rows(12), freq="MS")
    history, future = plan.window(plan.next_date, horizon=3)
    forecast = timesfm.timesfm_model(tmp_path)
    with (
        mock.patch.object(
            _PROVIDER.TimesFm2_5ModelForPrediction,
            "from_pretrained",
            return_value=(network, {}),
        ),
        mock.patch.object(network, "forward") as broken,
    ):
        broken.return_value.full_predictions = _TORCH.zeros((2, 8, 1))
        with pytest.raises(ValueError, match="forecast shape"):
            forecast(history, future, freq="MS")
        broken.return_value.full_predictions = _TORCH.full(
            (2, 8, 10), float("nan")
        )
        with pytest.raises(ValueError, match="non-finite"):
            forecast(history, future, freq="MS")
