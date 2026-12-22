# SPDX-License-Identifier: SUL-1.0
"""Checks which part of a history Toto 2.0 receives, with a tiny network."""

import importlib
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import hub_model, Predictor
from falak_ml.forecast import toto
from tests import test_forecast_toto_network as fixtures

_TORCH = pytest.importorskip("torch")
_network = fixtures._network  # pylint: disable=protected-access


def _provider(network, values, seen, horizon: int) -> np.ndarray:
    """Returns the provider's median for one series of whole patches."""
    target = _TORCH.tensor(np.asarray(values), dtype=_TORCH.float32)
    result = network.forecast(
        dict(
            target=target[None, None],
            target_mask=_TORCH.tensor(np.asarray(seen))[None, None],
            series_ids=_TORCH.zeros((1, 1), dtype=_TORCH.long),
        ),
        horizon=horizon,
    )
    return result[4].numpy().ravel()


def _panel(*series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ends all series on the same day and asks for five more days."""
    longest = max(map(len, series))
    dates = pd.date_range("2025", periods=longest + 5)
    frames = [
        pd.DataFrame(
            {
                "unique_id": f"s{index}",
                "ds": dates[longest - len(values) : longest],
                "y": np.asarray(values, dtype=float),
            }
        )
        for index, values in enumerate(series)
    ]
    keys = pd.MultiIndex.from_product(
        [[f"s{index}" for index in range(len(series))], dates[longest:]],
        names=["unique_id", "ds"],
    )
    return pd.concat(frames, ignore_index=True), keys.to_frame(index=False)


def test_short_series_repeat_their_first_value(network, tmp_path) -> None:
    """Series below one patch of four get a forecast, alone or in a batch."""
    series = [[7.0], [7.0, 9.0], [7.0, 9.0, 4.0]]
    expected = np.concatenate(
        [
            _provider(
                network, [7.0] * (4 - len(row)) + row, np.ones(4, bool), 5
            )
            for row in series
        ]
    )
    forecast = toto.toto_model(tmp_path)
    history, future = _panel(*series)
    np.testing.assert_allclose(
        forecast(history, future, freq="D")["prediction"], expected, rtol=1e-5
    )
    history, future = _panel(*series, np.arange(30) % 7)
    together = forecast(history, future, freq="D")["prediction"]
    np.testing.assert_allclose(together[:15], expected, rtol=1e-5)


@pytest.mark.usefixtures("network")
def test_short_series_in_a_predictor(tmp_path) -> None:
    """Neither 20 days in all nor a new series with 3 days stop a panel."""
    model = hub_model("toto", "Datadog/Toto-2.0-4m")
    history, _ = _panel(np.arange(20) % 7, [7.0, 9.0, 4.0])
    hub = pytest.importorskip("huggingface_hub")
    with mock.patch.object(hub, "snapshot_download", return_value=tmp_path):
        predictor = Predictor(2, min_history=10).fit(history, {"toto": model})
        result = predictor.predict()
        expected = model(
            history,
            result[["unique_id", "ds"]].reset_index(drop=True),
            freq="D",
        )
    np.testing.assert_allclose(
        result["prediction"], expected["prediction"], rtol=1e-5
    )


@pytest.mark.usefixtures("network")
@pytest.mark.parametrize("quantiles", [None, (0.1, 0.5)])
def test_model_by_id_reads_all_lengths_at_once(tmp_path, quantiles) -> None:
    """Five lengths take one call and get the same forecasts as alone."""
    model = hub_model("toto", "Datadog/Toto-2.0-4m", quantiles=quantiles)
    values = np.random.default_rng(9).normal(4.0, 1.0, 40)
    history, future = _panel(*(values[start:] for start in range(1, 40, 9)))
    groups = history.groupby("unique_id")
    hub = pytest.importorskip("huggingface_hub")
    network = importlib.import_module("toto2").Toto2Model
    with mock.patch.object(hub, "snapshot_download", return_value=tmp_path):
        alone = [
            model(rows, future[future["unique_id"] == name], freq="D")
            for name, rows in groups
        ]
        with mock.patch.object(
            network, "forecast", autospec=True, side_effect=network.forecast
        ) as forecast:
            together = model(history, future, freq="D")
    assert forecast.call_count == 1
    pd.testing.assert_frame_equal(
        together, pd.concat(alone, ignore_index=True), rtol=1e-5
    )
