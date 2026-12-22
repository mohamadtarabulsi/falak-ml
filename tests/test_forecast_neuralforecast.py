# SPDX-License-Identifier: SUL-1.0
"""Trains NeuralForecast architectures through Falak's forecast contract."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_SMALL = dict(input_size=14, max_steps=2, batch_size=2)


def _sales(gap=0):
    """Returns weekly cycles of unequal length and the following four days."""
    days = 60 + gap + 4
    rows = []
    for index, size in enumerate((days, days - 20)):
        time = np.arange(days - size, days)
        rows.append(
            pd.DataFrame(
                {
                    "unique_id": f"store {index}",
                    "ds": pd.Timestamp("2025-01-01")
                    + pd.to_timedelta(time, unit="D"),
                    "y": 10.0 * (index + 1) + np.sin(2 * np.pi * time / 7),
                    "price": np.cos(time),
                    "area": float(index),
                }
            )
        )
    rows = pd.concat(rows, ignore_index=True)
    ahead = rows["ds"] >= pd.Timestamp("2025-03-02")
    return rows[~ahead].reset_index(drop=True), rows[ahead].drop(columns="y")


@pytest.fixture(name="library", scope="module", autouse=True)
def _library():
    return pytest.importorskip("neuralforecast")


@pytest.mark.parametrize(
    "name, features, static",
    [
        ("iTransformer", ["price"], []),
        ("LSTM", ["price", "area"], ["area"]),
        ("TimeXer", ["price"], []),
        ("DLinear", [], []),
    ],
)
def test_points_follow_the_requested_rows(name, features, static):
    """Covers future, past and static inputs plus a reporting delay."""
    history, future = _sales(gap=2)
    columns = ["unique_id", "ds", *features]
    options = dict(_SMALL, patch_len=7) if name == "TimeXer" else _SMALL
    model = forecast.neuralforecast_model(name, static=static, **options)
    shuffled = future[columns].sample(frac=1, random_state=1)
    result = model(history[[*columns, "y"]], shuffled, freq="D")
    assert result.index.equals(shuffled.index)
    assert result[["unique_id", "ds"]].equals(shuffled[["unique_id", "ds"]])
    assert len(result) == 12 and np.isfinite(result["prediction"]).all()
    # The two levels differ by ten, far more than any training error here.
    means = result.groupby("unique_id")["prediction"].mean()
    ordered = model(history[[*columns, "y"]], future[columns], freq="D")
    assert ordered.groupby("unique_id")["prediction"].mean().equals(means)


def test_quantiles_and_saved_predictor(tmp_path):
    """Keeps the requested level order and reloads without the network."""
    history, future = _sales()
    history = history[["unique_id", "ds", "y"]]
    levels = (0.9, 0.1, 0.5)
    model = forecast.neuralforecast_quantiles(
        "NHITS", quantiles=levels, **_SMALL
    )
    rows = model(history, future[["unique_id", "ds"]], freq="D")
    assert rows["quantile"].tolist() == list(levels) * 8
    values = rows["prediction"].to_numpy().reshape(-1, 3)
    assert (values[:, 1] <= values[:, 2]).all()
    assert (values[:, 2] <= values[:, 0]).all()
    point = forecast.neuralforecast_model("NLinear", validation=4, **_SMALL)
    predictor = forecast.Predictor(2).fit(history, {"net": point}, windows=1)
    predictor.save(tmp_path / "net")
    restored = forecast.Predictor.load(tmp_path / "net", trusted=True)
    pd.testing.assert_frame_equal(restored.predict(), predictor.predict())
    later = future.assign(y=11.0)[["unique_id", "ds", "y"]].groupby("unique_id")
    assert len(restored.update(later.head(2), refit=True).predict()) == 4


def test_unsupported_inputs():
    """Names the architecture or option that cannot be used."""
    history, future = _sales()
    columns = ["unique_id", "ds", "price"]
    past = history[[*columns, "y"]]
    with pytest.raises(ValueError, match="DLinear cannot use known features"):
        forecast.neuralforecast_model("DLinear", **_SMALL)(
            past, future[columns], freq="D"
        )
    with pytest.raises(ValueError, match="cannot use static features"):
        forecast.neuralforecast_model("Informer", static=["price"], **_SMALL)(
            past, future[columns], freq="D"
        )
    with pytest.raises(ValueError, match="static must name"):
        forecast.neuralforecast_model("LSTM", static=["size"], **_SMALL)(
            past, future[columns], freq="D"
        )
    with pytest.raises(ValueError, match="Expected an architecture"):
        forecast.neuralforecast_model("Unknown")(
            past, future[columns], freq="D"
        )
    for name, options in (
        ("HINT", {}),
        ("LSTM", {"h": 3}),
        ("LSTM", {"static": "area"}),
        ("LSTM", {"device": "cuda:0"}),
        ("LSTM", {"validation": -1}),
    ):
        with pytest.raises(ValueError):
            forecast.neuralforecast_model(name, **options)
