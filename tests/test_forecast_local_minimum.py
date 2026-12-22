# SPDX-License-Identifier: SUL-1.0
"""Checks that the catalog and automatic windows agree with actual fits."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _daily(size):
    dates = pd.date_range("2025-01-01", periods=size)
    values = np.arange(size, dtype=float)
    return pd.DataFrame(
        {
            "unique_id": "item",
            "ds": dates,
            "y": 10 + values + np.sin(values),
            "available_at": dates,
        }
    )


@pytest.mark.parametrize(
    ("name", "options", "minimum"),
    [
        ("rolling_drift", {"window": 11}, 11),
        ("aggregate_baseline", {"window": 9}, 9),
        ("harmonic", {}, 8),
        ("mfles", {}, 4),
        ("auto_mfles", {}, 8),
        ("auto_mfles", {"windows": 3, "test_size": 3, "step": 1}, 9),
        ("arima", {"order": (1, 1, 0)}, 4),
        ("auto_arima", {"validation": 5}, 7),
        ("four_theta", {"period": 4}, 8),
        ("auto_theta", {"period": 4, "seasonality": True}, 8),
        ("ets", {"period": 4, "code": "AAA"}, 8),
        ("pretrained", {}, 28),
    ],
)
def test_auto_windows_respect_actual_history(name, options, minimum):
    """An extra window would start two rows before a valid training fit."""
    data = _daily(minimum + 4)
    model = forecast.model(name, **options)
    fitted = forecast.Predictor(2).fit(data, {"test": model}, windows="auto")
    assert set(fitted.validation_predictions().origin) == set(
        data.ds[minimum::2]
    )
    info = forecast.model_capabilities(name, **options)
    assert info.minimum_history(2) == minimum


@pytest.mark.parametrize("known", [False, True])
def test_auto_mfles_checks_inner_release_dates(known):
    """A valid outer window can still have unavailable inner inputs."""
    data = _daily(11)
    if known:
        data["promo"] = np.cos(np.arange(len(data)))
        data["known_at"] = data.ds.min() - pd.Timedelta(1, "D")
        data.loc[5, "known_at"] = data.ds[5]
    else:
        data.loc[3, "available_at"] = data.ds[4]
    model = forecast.auto_mfles(windows=2, step=1)
    predictor = forecast.Predictor(2, known=["promo"] if known else [])
    fitted = predictor.fit(data, {"test": model}, windows="auto")
    assert set(fitted.validation_predictions().origin) == {data.ds[9]}


def test_minimum_accounts_for_bridge():
    """Direct demand fits require targets at every lead after a gap."""
    info = forecast.model_capabilities("demand")
    assert info.minimum_history(2, bridge=1) == 31
    data = _daily(34)
    data.loc[29, "available_at"] = data.ds[30]
    fitted = forecast.Predictor(2).fit(
        data, {"test": forecast.model("demand")}, windows="auto"
    )
    assert set(fitted.validation_predictions().origin) == {data.ds[32]}


def test_unpenalized_vector_design():
    """VARIMA needs another row beyond the full unregularized design."""
    info = forecast.model_capabilities(
        "varima", order=(2, 1, 1), alpha=0, constant=True
    )
    assert info.minimum_history(2) == 11
