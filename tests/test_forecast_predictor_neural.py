# SPDX-License-Identifier: SUL-1.0
"""Exercise model comparison, calibration and deployment on the same grid."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("torch")


def _series(name="train", offset=0.0):
    steps = np.arange(54, dtype=float)
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range("2025-01-01", periods=len(steps)),
            "y": 5 + offset + steps * 0.3 + np.sin(steps),
        }
    )


def _network():
    return forecast.neural(context=5, hidden_size=4, epochs=1, seed=42)


@pytest.mark.parametrize("neural_first", (True, False))
def test_compare_save_update_and_refit(tmp_path, neural_first):
    rows = _series()
    models = {"network": _network(), "ridge": forecast.regression()}
    if not neural_first:
        models = dict(reversed(models.items()))
    predictor = forecast.Predictor(2).fit(
        rows.iloc[:-2], models, windows=2, calibration_windows=10
    )
    summary = predictor.fit_summary().set_index("model")
    assert summary.at["network", "strategy"] == "neural"
    assert summary.at["network", "estimator"] == "gru"
    named = predictor.predict(model="network")
    direct = (
        models["network"].fit(rows.iloc[:-2]).predict(rows.iloc[:-2], horizon=2)
    )
    np.testing.assert_allclose(named.prediction, direct.prediction)
    bounds = predictor.predict_intervals()
    assert (bounds.lower <= bounds.upper).all()
    path = tmp_path / "forecast"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(restored.predict_intervals(), bounds)
    pd.testing.assert_frame_equal(restored.predict(model="network"), named)
    assert restored.model_names == (*models, "ensemble")
    votes = predictor.weights
    with pytest.raises(ValueError):
        restored.update(rows.iloc[-1:])
    pd.testing.assert_frame_equal(restored.predict(), predictor.predict())
    restored.update(rows.iloc[-2:])
    assert restored.origin == predictor.origin + pd.Timedelta(2, "D")
    assert restored.weights == votes
    restored.refit_full()
    direct = models["network"].fit(rows).predict(rows, horizon=2)
    np.testing.assert_allclose(
        restored.predict(model="network").prediction, direct.prediction
    )
    assert restored.weights == votes


def test_transfer_keeps_reserved_ids_after_refit_and_save(tmp_path):
    source, target = _series(), _series("new", 5)
    predictor = forecast.Predictor(2).fit(source, {"n": _network()}, windows=2)
    adopted = predictor.transfer(target).refit_full()
    path = tmp_path / "adopted"
    adopted.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(adopted.predict(), restored.predict())
    assert set(restored.predict().unique_id) == {"new"}
    with pytest.raises(ValueError, match="disjoint"):
        restored.transfer(source)


@pytest.mark.parametrize("weight", (None, "weight"))
def test_max_gap_trains_the_network_on_carried_values(tmp_path, weight):
    """The network equals one fitted on a table that was filled by hand."""
    data = pd.concat(
        [_series("east"), _series("west", 7).iloc[3:]], ignore_index=True
    ).assign(weight=1.0)
    missing = [20, 21, 80]
    predictor = forecast.Predictor(2, max_gap=2, sample_weight=weight).fit(
        data.drop(index=missing), {"n": _network()}, windows=2
    )
    by_hand = data.copy()
    by_hand.loc[missing, "y"] = np.nan
    by_hand.loc[missing, "weight"] = 0.0
    by_hand["y"] = by_hand["y"].ffill()
    recipe = _network()
    direct = recipe.fit(by_hand, sample_weight=weight)
    history = by_hand[["unique_id", "ds", "y"]]
    np.testing.assert_allclose(
        predictor.predict().prediction,
        direct.predict(history, horizon=2).prediction,
    )
    path = tmp_path / "gaps"
    predictor.save(path)
    loaded = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(loaded.predict(), predictor.predict())
    # The second new day of the west series is a gap as well.
    days = pd.date_range(data["ds"].max(), periods=3)[1:]
    new = pd.DataFrame(
        {
            "unique_id": ["east", "east", "west"],
            "ds": [*days, days[0]],
            "y": [20.0, 21.0, 27.0],
            "weight": 1.0,
        }
    )
    loaded.update(new)
    carried = pd.DataFrame({"unique_id": "west", "ds": days[1:], "y": 27.0})
    history = pd.concat([history, new.drop(columns="weight"), carried])
    np.testing.assert_allclose(
        loaded.predict().prediction,
        direct.predict(history, horizon=2).prediction,
    )


def test_network_forecasts_a_short_series_that_fills_its_context():
    """Training needs a target block as well, a forecast only the context."""
    recipe = forecast.neural(
        context=5, block_size=3, hidden_size=4, epochs=1, validation_windows=1
    )
    data = pd.concat(
        [
            _series(),
            _series("five", 9).tail(5),
            _series("four", 3).tail(4),
        ],
        ignore_index=True,
    )
    predictor = forecast.Predictor(2, min_history=30).fit(
        data, {"n": recipe}, windows=2
    )
    routes = predictor.short_series.set_index("unique_id")["method"]
    assert routes.to_dict() == {"five": "fitted", "four": "baseline"}
    issued = predictor.predict().set_index("unique_id")["prediction"]
    network = recipe.fit(data[data["unique_id"] == "train"])
    five = data[data["unique_id"] == "five"]
    np.testing.assert_allclose(
        issued["five"], network.predict(five, horizon=2)["prediction"]
    )


def test_unordered_known_features_are_restorable(tmp_path):
    rows = pd.concat(
        [_series().iloc[4:], _series("east", 7)], ignore_index=True
    )
    rows["wind"] = rows.ds.dt.day_of_year * 0.5
    rows["cost"] = rows.ds.dt.day_of_week + 1
    rows["known_at"] = rows.ds - pd.Timedelta(5, "D")
    rows["weight"] = rows.cost / 3
    rows["district"] = rows.unique_id
    rows["capacity"] = 10
    rows["lag"] = rows.wind + 1
    predictor = forecast.Predictor(
        2,
        known=("wind", "cost"),
        categorical=("district",),
        past=("lag",),
        static=("capacity",),
        sample_weight="weight",
    ).fit(rows, {"n": _network()}, windows=2)
    future = predictor.make_future_dataframe().assign(
        wind=1, cost=2, known_at=rows.ds.min()
    )
    path = tmp_path / "panel"
    predictor.save(path)
    loaded = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(
        predictor.predict(future), loaded.predict(future)
    )
    future["known_at"] = loaded.origin
    with pytest.raises(ValueError):
        loaded.predict(future)


def test_known_by_lead_refused_before_training():
    with pytest.raises(ValueError, match="known_by_horizon"):
        forecast.Predictor(
            2, known=("price",), known_by_horizon={1: ("price",), 2: ()}
        ).fit(
            _series().assign(price=1, known_at=pd.Timestamp("2022-01-01")),
            {"n": _network()},
            windows=2,
        )


@pytest.mark.parametrize(
    "invalid", [{"reserved": ["a", "a"]}, {"extra": True}, {"reserved": None}]
)
def test_reject_invalid_neural_metadata(tmp_path, invalid):
    predictor = forecast.Predictor(2).fit(
        _series(), {"n": _network()}, windows=1
    )
    path = tmp_path / "predictor"
    predictor.save(path)
    with zipfile.ZipFile(path) as saved:
        info = json.loads(saved.read("predictor.json"))
        payload = saved.read("0.model")
    info["recipes"][0][1].update(invalid)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("predictor.json", json.dumps(info))
        archive.writestr("0.model", payload)
    with pytest.raises(ValueError, match="schema disagree"):
        forecast.Predictor.load(path)
