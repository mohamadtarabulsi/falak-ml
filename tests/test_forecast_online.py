# SPDX-License-Identifier: SUL-1.0
"""Checks incremental forecasts against independent weighted batch fits."""

import pathlib

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast import online


def _panel(count: int = 60, freq: str = "D") -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=count, freq=freq)
    rng = np.random.default_rng(10)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["west", "east"], count),
            "ds": dates.append(dates),
            "y": np.repeat([500, -30], count)
            + np.tile(np.arange(count) * 0.1, 2)
            + rng.normal(size=count * 2),
        }
    )


def _reference(values: np.ndarray, forgetting: float, steps: int) -> np.ndarray:
    """Fits a fresh batch regressor using the entire available history."""
    lags = [7, 1, 3]
    features = np.column_stack([values[max(lags) - lag : -lag] for lag in lags])
    weights = forgetting ** np.arange(len(features) - 1, -1, -1)
    model = linear_model.Ridge(alpha=0.4, solver="svd")
    model.fit(features, values[max(lags) :], sample_weight=weights)
    predictions = list(values)
    for _ in range(steps):
        inputs = [[predictions[-lag] for lag in lags]]
        predictions.append(model.predict(inputs)[0])
    return np.asarray(predictions[-steps:])


@pytest.mark.parametrize("forgetting", [1.0, 0.9, 0.02])
@pytest.mark.parametrize("freq", ["D", "W-MON", "MS", "15min"])
def test_updates_match_weighted_batch_fit(forgetting: float, freq: str) -> None:
    """Batch boundaries, input order and prediction calls have no effect."""
    data = _panel(freq=freq)
    dates = data["ds"].drop_duplicates().to_list()
    model = online.fit_online(
        data[data["ds"] < dates[8]],
        freq=freq,
        lags=[7, 1, 3],
        alpha=0.4,
        forgetting=forgetting,
    )
    for stop in [8, 9, 16, 17, 55, 59]:
        new = data[data["ds"].between(model.origin, dates[stop - 1])]
        if not new.empty:
            assert model.update(new.sample(frac=1, random_state=3)) is model
        assert model.origin == dates[stop]
        result = model.predict(5)
        pd.testing.assert_frame_equal(result, model.predict(5))
        assert result["n_train"].eq(stop).all()
        assert result["bridge"].eq(0).all()
        assert result["origin"].eq(dates[stop]).all()
        assert result["train_end"].eq(dates[stop - 1]).all()
        assert result["model"].eq("online_ridge").all()
        assert result["unique_id"].tolist() == ["east"] * 5 + ["west"] * 5
        for key, rows in result.groupby("unique_id"):
            values = data.loc[data["unique_id"] == key, "y"].to_numpy()[:stop]
            assert rows["ds"].tolist() == list(
                pd.date_range(dates[stop], periods=5, freq=freq)
            )
            assert rows["reference"].eq(values[-1]).all()
            assert rows["horizon"].tolist() == [1, 2, 3, 4, 5]
            np.testing.assert_allclose(
                rows["prediction"],
                _reference(values, forgetting, 5),
                atol=1e-9,
                rtol=1e-10,
            )


def test_one_late_label_holds_back_every_series() -> None:
    """The release boundary is strict even when later labels arrive first."""
    data = _panel(25)
    dates = data["ds"].drop_duplicates().to_list()
    data["available_at"] = data["ds"]
    data.loc[17, "available_at"] = dates[22]
    data.loc[17, "y"] = 10_000
    model = online.fit_online(data[data["ds"] < dates[19]])
    earlier = online.fit_online(data[data["ds"] < dates[17]])
    for stop in (19, 20, 22):
        if stop != 19:
            rows = data[data["ds"].between(model.origin, dates[stop - 1])]
            model.update(rows)
        expected = earlier.predict(stop - 17 + 3).groupby("unique_id").tail(3)
        result = model.predict(3)
        assert result["bridge"].eq(stop - 17).all()
        assert result["n_train"].eq(17).all()
        assert result["train_end"].eq(dates[16]).all()
        assert result["ds"].tolist() == expected["ds"].tolist()
        np.testing.assert_allclose(result["prediction"], expected["prediction"])
    model.update(data[data["ds"] == dates[22]])
    fresh = online.fit_online(data[data["ds"] < dates[23]])
    pd.testing.assert_frame_equal(
        model.predict(4), fresh.predict(4), atol=1e-8, rtol=1e-8
    )


def test_unpublished_values_cannot_affect_fit_or_update() -> None:
    data = _panel()
    dates = data["ds"].drop_duplicates().to_list()
    data["available_at"] = data["ds"] + pd.to_timedelta(
        np.full(len(data), 2), unit="D"
    )
    changed = data.copy()
    changed.loc[changed["ds"] >= dates[58], "y"] *= -1e6
    first = data["ds"] < dates[59]
    predictions = []
    for rows in (data, changed):
        fitted = online.fit_online(rows[first])
        fitted.update(rows[~first])
        predictions.append(fitted.predict(5))
    pd.testing.assert_frame_equal(predictions[0], predictions[1])
    assert predictions[0]["bridge"].eq(2).all()


def test_csv_and_utc_normalization(tmp_path: pathlib.Path) -> None:
    dates = pd.date_range("2024-01-01", periods=24, tz="Asia/Tokyo")
    data = pd.DataFrame({"ds": dates, "y": 9.0})
    data.iloc[:20].to_csv(tmp_path / "history.csv", index=False)
    data.iloc[20:].to_csv(tmp_path / "batch.csv", index=False)
    model = online.fit_online(tmp_path / "history.csv")
    model.update(tmp_path / "batch.csv")
    assert model.origin == pd.Timestamp("2024-01-24T15:00:00")
    result = model.predict(5)
    assert result["unique_id"].eq("series").all()
    assert result["prediction"].eq(9).all()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"lags": []}, "sequence"),
        ({"lags": "12"}, "sequence"),
        ({"lags": 1}, "sequence"),
        ({"lags": [1, 1]}, "distinct"),
        ({"lags": [True]}, "integer"),
        ({"lags": [0]}, "integer"),
        ({"lags": [60]}, "61 published"),
        ({"alpha": 0}, "alpha"),
        ({"alpha": 10**500}, "alpha"),
        ({"alpha": np.inf}, "alpha"),
        ({"alpha": np.timedelta64(1, "D")}, "alpha"),
        ({"forgetting": True}, "forgetting"),
        ({"forgetting": "0.9"}, "forgetting"),
        ({"forgetting": np.nan}, "forgetting"),
        ({"forgetting": 1.1}, "forgetting"),
    ],
)
def test_invalid_options(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        online.fit_online(_panel(), **kwargs)


def test_published_history_required() -> None:
    with pytest.raises(ValueError, match="common published"):
        online.fit_online(_panel().assign(available_at="2025-01-01"))
    data = _panel(18)
    late = data["ds"] + pd.to_timedelta(np.full(len(data), 4), unit="D")
    with pytest.raises(ValueError, match="15 published"):
        online.fit_online(data.assign(available_at=late))


def test_failed_updates_preserve_last_valid_state() -> None:
    data = _panel()
    history = data[data["ds"] < "2024-02-01"]
    new = data[data["ds"] >= "2024-02-01"]
    model = online.fit_online(history)
    expected = model.predict(4)
    with pytest.raises(ValueError, match="horizon"):
        model.predict(True)
    for wrong in (history, new[new["ds"] > "2024-02-01"]):
        with pytest.raises(ValueError, match="must start"):
            model.update(wrong)
    with pytest.raises(ValueError, match="original series"):
        model.update(new[new["unique_id"] == "east"])
    with pytest.raises(ValueError, match="Scale targets"):
        model.update(new.assign(y=np.resize([1e308, -1e308], len(new))))
    pd.testing.assert_frame_equal(model.predict(4), expected)
    model.update(new)
    pd.testing.assert_frame_equal(
        model.predict(4), online.fit_online(data).predict(4)
    )


def test_nonfinite_forecast_preserves_model() -> None:
    data = pd.DataFrame(
        {"ds": pd.date_range("2024-01-01", periods=4), "y": [1, 2, 4, 8]}
    )
    model = online.fit_online(data, lags=(1,), alpha=0.01)
    before = model.predict(2)
    with pytest.raises(ValueError, match="nonfinite"):
        model.predict(1100)
    pd.testing.assert_frame_equal(model.predict(2), before)


def test_saved_model_goes_on_with_the_next_batch(tmp_path) -> None:
    """Reopens the file for each batch, with labels still waiting."""
    data = _panel()
    data["available_at"] = data["ds"] + pd.Timedelta(2, "D")
    dates = [pd.Timestamp("2024-01-01") + pd.Timedelta(d, "D") for d in (0, 50)]
    kept = online.fit_online(data[data["ds"] < dates[1]])
    path = tmp_path / "online.falak"
    forecast.save_object(kept, path)
    for day in pd.date_range(dates[1], data["ds"].max()):
        batch = data[data["ds"] == day]
        kept.update(batch)
        forecast.save_object(
            forecast.load_object(path, trusted=True).update(batch), path
        )
    restored = forecast.load_object(path, trusted=True)
    pd.testing.assert_frame_equal(restored.predict(7), kept.predict(7))
