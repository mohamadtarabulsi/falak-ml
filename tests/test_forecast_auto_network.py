# SPDX-License-Identifier: SUL-1.0
"""When auto mode also trains a new neural network."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _auto_network


def _panel(series, days):
    dates = pd.date_range("2024-01-01", periods=days)
    level = np.arange(days) % 7 + 10.0
    return pd.DataFrame(
        {
            "unique_id": np.repeat([f"s{n}" for n in range(series)], days),
            "ds": np.tile(dates, series),
            "y": np.tile(level, series),
        }
    )


@pytest.fixture(name="installed")
def _installed(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: name)


@pytest.mark.usefixtures("installed")
def test_network_needs_enough_rows():
    data = _panel(40, 1_000)
    assert _auto_network.worthwhile(data, 7, "D", 10, "high_quality")
    data.loc[0, "y"] = np.nan
    assert not _auto_network.worthwhile(data, 7, "D", 10, "high_quality")


@pytest.mark.usefixtures("installed")
def test_fast_setting_skips_the_network():
    data = _panel(40, 1_000)
    assert not _auto_network.worthwhile(data, 7, "D", 10, "medium_quality")


@pytest.mark.usefixtures("installed")
def test_every_series_must_be_long_enough():
    # Ten tests of 7 days, a block to read and one to learn from: 81 days.
    data = _panel(40, 1_000)
    short = _panel(1, 81).assign(unique_id="new")
    longer = pd.concat([data, short])
    assert _auto_network.worthwhile(longer, 7, "D", 10, "high_quality")
    assert _auto_network.options(longer, 7, "D", 10)["context"] == 2
    shorter = pd.concat([data, short.iloc[1:]])
    assert not _auto_network.worthwhile(shorter, 7, "D", 10, "high_quality")


def test_network_needs_pytorch(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    data = _panel(40, 1_000)
    assert not _auto_network.worthwhile(data, 7, "D", 10, "high_quality")


def test_auto_compares_the_network_with_the_other_models(monkeypatch):
    pytest.importorskip("torch")
    data = _panel(3, 120)
    monkeypatch.setattr(_auto_network, "ROWS", len(data))
    result = forecast.auto(data, horizon=7, pretrained=False)
    assert result.settings.models == [_auto_network.NAME]
    assert _auto_network.NAME in set(result.predictor.leaderboard()["model"])
    expected = np.arange(120, 127) % 7 + 10.0
    values = result.forecast.set_index("ds").loc[:, "forecast"]
    for _, found in values.groupby(result.forecast["unique_id"].to_numpy()):
        np.testing.assert_allclose(found, expected, atol=0.5)
