# SPDX-License-Identifier: SUL-1.0
"""Verify isolated calendar fitting on panels with staggered end dates."""

import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _series_encoder_archive as archive


def _rows(count=3, series="A", freq="D"):
    dates = pd.date_range("2025-01-01", periods=count, freq=freq)
    return pd.DataFrame({"unique_id": series, "ds": dates, "y": range(count)})


def _panel():
    return pd.concat([_rows(), _rows(6, "B")])


def _fit(data, **kwargs):
    recipe = forecast.SequentialEncoder(position=True, scale=False)
    return forecast.fit_series_encoder(data, recipe, **kwargs)


def test_independent_positions_preserve_input_index_and_order():
    data = _panel().sample(frac=1, random_state=19)
    fitted = _fit(data)
    result = fitted.transform(data)
    pd.testing.assert_frame_equal(result[data.columns], data)
    anchors = data.groupby("unique_id")["ds"].transform("max")
    np.testing.assert_array_equal(result.known_at, anchors)
    np.testing.assert_array_equal(
        result.time_position, (data.ds - anchors).dt.days
    )
    assert len(fitted) == 2
    assert fitted.columns == ("time_position",)
    assert "known_at" not in fitted.transform(data, past=True)


def test_longer_series_does_not_change_shorter_series_state():
    recipe = forecast.SequentialEncoder(
        cyclic=["weekday"], calendar=["month"], position=True
    )
    data = _panel()
    fitted = forecast.fit_series_encoder(data, recipe)
    changed = forecast.fit_series_encoder(
        pd.concat([_rows(), _rows(80, "B")]), recipe
    )
    assert fitted["A"] == changed["A"] == recipe.fit(_rows())
    assert fitted["B"] != changed["B"]
    assert fitted["A"].center[-1] == -1
    assert fitted["A"].scale[-1] == pytest.approx(np.sqrt(2 / 3))
    assert fitted["A"].known_at == pd.Timestamp("2025-01-03")
    assert (fitted.transform(_rows()).known_at < "2025-01-04").all()


def test_validation_windows_are_relative_and_exclude_unpublished_labels():
    data = pd.concat([_rows(8), _rows(11, "B")], ignore_index=True)
    releases = data.ds.tolist()
    releases[5] = pd.Timestamp("2025-01-07")
    data.attrs["forecast_releases"] = tuple(releases)
    fitted = _fit(data, validation_windows=1, block_size=2)
    assert fitted["A"].known_at == pd.Timestamp("2025-01-05")
    assert fitted["B"].known_at == pd.Timestamp("2025-01-09")
    assert fitted.transform(data).time_position.tolist() == [
        *range(-4, 4),
        *range(-8, 3),
    ]


def test_existing_publications_are_never_advanced():
    data = _panel()
    data["available_at"] = data.ds
    data["known_at"] = data.ds
    data.attrs["forecast_releases"] = tuple(data.ds + pd.Timedelta(days=1))
    data.attrs["forecast_known_at"] = tuple(data.ds + pd.Timedelta(days=2))
    with pytest.raises(ValueError, match="released before"):
        _fit(data)
    fitted = _fit(data, origin=pd.Timestamp("2025-01-08"))
    result = fitted.transform(data)
    assert result.known_at.dt.day.tolist() == [4, 4, 5, 7, 7, 7, 7, 7, 8]
    assert result.attrs["forecast_known_at"] == tuple(result.known_at)
    assert data.known_at.equals(data.ds)
    data.attrs["forecast_releases"] = ()
    with pytest.raises(ValueError, match="forecast_releases"):
        _fit(data)


def test_panel_frequency_and_input_identifier_types():
    data = _rows(5, 10, freq="MS")
    fitted = _fit(forecast.prepare(data, freq="MS"))
    assert list(fitted) == ["10"]
    future = _rows(7, 10, "MS").tail(2).assign(y=np.nan)
    result = fitted.future(future)
    assert result.time_position.tolist() == [1.0, 2.0]
    assert result.unique_id.tolist() == [10, 10]
    assert "y" not in result
    with pytest.raises(ValueError, match="Unseen"):
        fitted.future(future.assign(unique_id="010"))
    with pytest.raises(ValueError, match="observed y"):
        fitted.future(data)


def test_round_trip_preserves_regression_backtests_and_forecasts(tmp_path):
    data = pd.concat([_rows(35, "A"), _rows(42, "東京")])
    recipe = forecast.SequentialEncoder(position=True, cyclic=["weekday"])
    fitted = forecast.fit_series_encoder(data, recipe, validation_windows=16)
    path = tmp_path / "fitted.json"
    fitted.save(path)
    restored = forecast.SeriesEncoder.load(path)
    assert restored == fitted
    future = data.groupby("unique_id").tail(1).drop(columns="y")
    future["ds"] += pd.Timedelta(days=1)

    def predict(encoder):
        frame = pd.concat(
            [encoder.transform(data), encoder.future(future)], ignore_index=True
        )
        return forecast.run_independent(
            frame,
            {"ridge": forecast.regression(calendar=False)},
            known=encoder.columns,
            horizon=1,
            windows=2,
            level=None,
            select=False,
        )

    expected, actual = predict(fitted), predict(restored)
    pd.testing.assert_frame_equal(expected.backtest, actual.backtest)
    pd.testing.assert_frame_equal(expected.future, actual.future)
    ridge = actual.future.query("model == 'ridge'")
    assert sorted(ridge.ds) == sorted(future.ds)
    np.testing.assert_allclose(
        ridge.sort_values("ds").prediction, [35, 42], atol=1
    )


def test_reject_invalid_plan_id_or_calendar():
    with pytest.raises(ValueError, match="SequentialEncoder"):
        forecast.fit_series_encoder(_panel(), {})
    with pytest.raises(ValueError, match="unique_id"):
        _fit(_panel().drop(columns="unique_id"))
    with pytest.raises(ValueError, match="at least one"):
        forecast.SeriesEncoder({})
    member = _fit(_rows())["A"]
    with pytest.raises(ValueError, match="string IDs"):
        forecast.SeriesEncoder({1: member})
    other = forecast.SequentialEncoder(calendar=["weekday"]).fit(_rows())
    with pytest.raises(ValueError, match="common"):
        forecast.SeriesEncoder({"A": member, "B": other})


def test_series_archive_rejects_bad_records(tmp_path, monkeypatch):
    path = tmp_path / "fitted.json"
    fitted = _fit(_panel())
    fitted.save(path)
    payload = path.read_text(encoding="utf-8")
    malformed = json.loads(payload)
    malformed["series"]["A"]["scale"] = [0.0]
    for invalid in (
        json.dumps(malformed),
        payload.replace('"A":', '"A":null, "A":'),
        payload.replace('"B":', '" ":'),
        "[]",
        "[" * 20000,
    ):
        path.write_text(invalid, encoding="utf-8")
        with pytest.raises(ValueError):
            forecast.SeriesEncoder.load(path)
    monkeypatch.setattr(archive, "_MAX_BYTES", 20)
    with pytest.raises(ValueError, match="Oversized"):
        fitted.save(path, data_only=True)
    with pytest.raises(ValueError, match="Oversized"):
        forecast.SeriesEncoder.load(path)


def test_custom_functions_cannot_replace_valid_archive(tmp_path):
    path = tmp_path / "fitted.json"
    fitted = _fit(_rows())
    fitted.save(path)
    recipe = forecast.SequentialEncoder(custom={"day": lambda date: date.day})
    custom = forecast.fit_series_encoder(_rows(), recipe)
    with pytest.raises(ValueError, match="custom"):
        custom.save(path, data_only=True)
    assert forecast.SeriesEncoder.load(path) == fitted
