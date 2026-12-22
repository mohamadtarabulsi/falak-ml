# SPDX-License-Identifier: SUL-1.0
"""Predictors that learn from series which stopped before the others."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_LAST = "2024-04-30"


def _series(name, start, end, slope=0.1, level=100.0):
    """Builds a straight line with a price and a sector label."""
    dates = pd.date_range(start, end)
    steps = np.arange(len(dates), dtype=float)
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": dates,
            "y": level + slope * steps + 0.01 * np.sin(steps),
            "price": 1.0 + steps % 2,
            "known_at": pd.Timestamp("2023-01-01"),
            "sector": "closed" if name == "gone" else "open",
        }
    )


def _running():
    return [
        _series("a", "2024-01-01", _LAST),
        _series("b", "2024-02-01", _LAST, level=50.0),
    ]


def _panel(end="2024-04-23", slope=-1.0):
    """Adds a falling series that stops a week early."""
    gone = _series("gone", "2024-01-01", end, slope)
    return pd.concat([*_running(), gone], ignore_index=True)


def _fit(data, windows=4, **options):
    models = {
        "ridge": forecast.regression(lags=(1, 2)),
        "naive": forecast.model("naive"),
    }
    predictor = forecast.Predictor(3, keep_ended=True, **options)
    return predictor.fit(data, models, windows=windows)


def test_ended_series_train_without_a_forecast():
    data = _panel()
    predictor = _fit(data)
    # The same recipe on every row that existed is the reference.
    expected = forecast.predict_staggered(
        data[["unique_id", "ds", "y"]],
        forecast.regression(lags=(1, 2)),
        horizon=3,
    )
    expected = expected[expected["unique_id"] != "gone"]
    issued = predictor.predict(model="ridge")
    assert issued["unique_id"].unique().tolist() == ["a", "b"]
    np.testing.assert_allclose(issued["prediction"], expected["prediction"])
    alone = _fit(pd.concat(_running())).predict(model="ridge")
    assert not np.allclose(issued["prediction"], alone["prediction"])


def test_windows_score_only_dates_with_an_outcome():
    """The last horizon before the end is incomplete, later ones are absent."""
    predictor = _fit(_panel())
    rows = predictor.validation_predictions()
    origins = pd.to_datetime(
        ["2024-04-19", "2024-04-22", "2024-04-25", "2024-04-28"]
    )
    for _, table in rows.groupby("model"):
        counts = table.groupby(["unique_id", "origin"]).size().unstack()
        assert counts.columns.tolist() == origins.tolist()
        assert counts.loc["a"].tolist() == [3, 3, 3, 3]
        assert counts.loc["gone"].dropna().tolist() == [3, 2]
    gone = rows[(rows["unique_id"] == "gone") & (rows["model"] == "ensemble")]
    truth = _panel().merge(gone, on=["unique_id", "ds"])
    assert truth["y"].tolist() == truth["actual"].tolist()
    report = predictor.ended_series.iloc[0]
    assert report["unique_id"] == "gone"
    assert report["last"] == pd.Timestamp("2024-04-23")
    assert (report["rows"], report["windows"]) == (114, 2)


def test_a_model_never_sees_the_end_coming():
    """Rows after an origin cannot change the forecast made there."""
    rows = _fit(_panel()).validation_predictions()
    other = _panel(end="2024-04-20")
    changed = _fit(other).validation_predictions()
    keys = ["model", "unique_id", "ds"]
    first = rows["origin"].min()
    left, right = (
        table[(table["origin"] == first) & (table["model"] != "ensemble")]
        .set_index(keys)["prediction"]
        .sort_index()
        for table in (rows, changed)
    )
    pd.testing.assert_series_equal(left.loc[right.index], right)
    assert len(right) == len(left) - 2


def test_short_or_late_releases_are_not_scored():
    """Every model must have enough released rows at an origin."""
    brief = _series("brief", "2024-04-18", "2024-04-26")
    data = pd.concat([_panel(), brief], ignore_index=True)
    models = {
        "week": forecast.regression(lags=(1, 7)),
        "naive": forecast.model("naive"),
    }
    predictor = forecast.Predictor(3, keep_ended=True)
    predictor.fit(data, models, windows=4)
    counts = predictor.ended_series.set_index("unique_id")["windows"]
    assert counts.to_dict() == {"brief": 1, "gone": 2}

    data["available_at"] = data["ds"] + pd.Timedelta(hours=20)
    late = (data["unique_id"] == "brief") & (data["ds"] >= "2024-04-24")
    data.loc[late, "available_at"] = pd.Timestamp("2024-04-29")
    predictor = forecast.Predictor(3, keep_ended=True)
    predictor.fit(data, models, windows=4)
    counts = predictor.ended_series.set_index("unique_id")["windows"]
    assert counts.to_dict() == {"brief": 0, "gone": 2}


def test_known_inputs_and_labels():
    """Inputs beyond the end are unknown, so only full horizons are scored."""
    predictor = _fit(
        _panel(), known=["price"], categorical=["sector"], windows=4
    )
    rows = predictor.validation_predictions()
    gone = rows[(rows["unique_id"] == "gone") & (rows["model"] == "ridge")]
    assert gone["origin"].unique().tolist() == [pd.Timestamp("2024-04-19")]
    future = predictor.make_future_dataframe()
    assert set(future["unique_id"]) == {"a", "b"}
    future = future.assign(price=1.0, known_at=pd.Timestamp("2023-01-01"))
    assert np.isfinite(predictor.predict(future=future)["prediction"]).all()
    member = predictor.get_model("ridge")
    assert member.categories == {"sector": ("closed", "open")}


def test_gap_limit_separates_a_pause_from_an_end():
    data = _panel()
    paused = _series("pause", "2024-01-01", "2024-04-28", 0.5)
    data = pd.concat([data, paused], ignore_index=True)
    data = data.drop(index=data.index[(data["ds"] == "2024-04-10")])
    predictor = _fit(data, max_gap=2)
    assert predictor.ended_series["unique_id"].tolist() == ["gone"]
    issued = predictor.predict(model="naive")
    assert issued["unique_id"].unique().tolist() == ["a", "b", "pause"]
    filled = predictor.filled
    assert filled["ds"].max() == pd.Timestamp(_LAST)
    assert "gone" not in filled["unique_id"].tolist()


def test_calibration_reserves_dates_and_skips_ended_series():
    predictor = forecast.Predictor(1, keep_ended=True)
    predictor.fit(
        _panel(end="2024-04-26"),
        {"ridge": forecast.regression(lags=(1, 2))},
        windows=3,
        calibration_windows=20,
    )
    held = predictor.calibration_predictions()
    assert set(held["unique_id"]) == {"a", "b"}
    chosen = predictor.validation_predictions()
    assert "gone" in set(chosen["unique_id"])
    assert chosen["available_at"].max() < held["origin"].min()
    bounds = predictor.predict_intervals(level=0.8)
    assert (bounds["upper"] > bounds["lower"]).all()


def test_saved_predictor_keeps_ended_rows(tmp_path):
    predictor = _fit(_panel())
    path = tmp_path / "ended.falak"
    predictor.save(path, data_only=True)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(restored.ended_series, predictor.ended_series)
    pd.testing.assert_frame_equal(
        restored.refit_full().predict(), predictor.predict()
    )


def test_update_moves_a_series_that_stopped():
    data = _panel()
    predictor = _fit(data)
    days = pd.date_range("2024-05-01", periods=2)
    new = pd.DataFrame({"unique_id": "a", "ds": days, "y": [112.0, 112.1]})
    last = pd.DataFrame({"unique_id": "b", "ds": days[:1], "y": [59.0]})
    predictor.update(pd.concat([new, last], ignore_index=True), refit=True)
    ended = predictor.ended_series.set_index("unique_id")
    assert ended["last"].to_dict() == {
        "b": days[0],
        "gone": pd.Timestamp("2024-04-23"),
    }
    issued = predictor.predict(model="ridge")
    assert issued["unique_id"].unique().tolist() == ["a"]
    everything = pd.concat([data[["unique_id", "ds", "y"]], new, last])
    expected = forecast.predict_staggered(
        everything, forecast.regression(lags=(1, 2)), horizon=3
    )
    expected = expected.loc[expected["unique_id"] == "a", "prediction"]
    np.testing.assert_allclose(issued["prediction"], expected)
    with pytest.raises(ValueError, match="Every fitted series ended"):
        predictor.update(new.assign(unique_id="z", ds=days + days.freq * 2))


def test_update_and_reload_with_gaps_and_short_series(tmp_path):
    """Both options together keep each series in one place."""
    brief = _series("brief", "2024-04-20", _LAST)
    data = pd.concat([_panel(), brief], ignore_index=True)
    predictor = _fit(data, windows=2, max_gap=1, min_history=30)
    days = pd.date_range("2024-05-01", periods=3)
    new = pd.DataFrame({"unique_id": "a", "ds": days, "y": 112.0})
    b = pd.DataFrame({"unique_id": "b", "ds": days[1:2], "y": 59.0})
    predictor.update(pd.concat([new, b], ignore_index=True))
    assert predictor.ended_series["unique_id"].tolist() == ["brief", "gone"]
    assert predictor.short_series.empty
    path = tmp_path / "both.falak"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(restored.predict(), predictor.predict())


def test_transfer_rejects_a_series_seen_in_training():
    predictor = _fit(_panel())
    moved = _series("gone", "2024-03-01", "2024-05-05")
    with pytest.raises(ValueError, match="requires new series IDs"):
        predictor.transfer(moved)
    fresh = predictor.transfer(moved.assign(unique_id="new"))
    assert fresh.predict()["unique_id"].unique().tolist() == ["new"]
    assert fresh.ended_series.empty


def test_no_ended_series_changes_nothing():
    data = pd.concat(_running(), ignore_index=True)
    kept, plain = _fit(data), forecast.Predictor(3)
    models = {
        "ridge": forecast.regression(lags=(1, 2)),
        "naive": forecast.model("naive"),
    }
    plain.fit(data, models, windows=4)
    pd.testing.assert_frame_equal(kept.predict(), plain.predict())
    pd.testing.assert_frame_equal(kept.leaderboard(), plain.leaderboard())
    assert kept.ended_series.empty


def test_errors_name_the_option():
    data = _panel()
    with pytest.raises(ValueError, match="keep_ended=True"):
        forecast.Predictor(3).fit(data)
    with pytest.raises(ValueError, match="keep_ended must be a boolean"):
        forecast.Predictor(3, keep_ended="yes")
    joint = {"var": forecast.model("varima", order=(1, 0, 0))}
    with pytest.raises(ValueError, match="cannot score series that ended"):
        forecast.Predictor(3, keep_ended=True).fit(data, joint, windows=4)
    with pytest.raises(ValueError, match="without keep_ended"):
        forecast.Predictor(3, keep_ended=True).fit_quantiles(data)
