# SPDX-License-Identifier: SUL-1.0
"""Test calendar, relative and custom encoders at real forecast cutoffs."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _data(count=20, *, start="2025-01-01", freq="D"):
    dates = pd.date_range(start, periods=count, freq=freq)
    return pd.DataFrame({"ds": dates, "y": np.arange(count, dtype=float)})


def test_local_time_and_utc_position_across_dst():
    """The missing wall-clock hour consumes just one UTC step."""
    raw = _data(2, start="2025-03-09T06:00Z", freq="h")
    functions = {"open": lambda date: np.bool_(date.hour >= 3)}
    encoder = forecast.SequentialEncoder(
        cyclic=["hour_of_day"],
        calendar=["hour", "utc_offset"],
        position=True,
        custom=functions,
        timezone="America/New_York",
        scale=False,
    )
    panel = forecast.prepare(raw, freq="h")
    fitted = encoder.fit(panel)
    assert isinstance(fitted, forecast.FittedEncoder)
    functions.clear()
    result = fitted.transform(panel)
    assert fitted.columns == (
        "time_hour_sin",
        "time_hour_cos",
        "time_hour",
        "time_utc_offset",
        "time_position",
        "time_open",
    )
    assert list(result.time_open) == [0, 1]
    assert list(result.time_utc_offset) == [-300, -240]
    assert list(result.time_position) == [-1, 0]
    hours = np.array([1, 3])
    np.testing.assert_allclose(result.time_hour, hours / 23 - 0.5)
    np.testing.assert_allclose(result.time_hour_cos, np.cos(hours * np.pi / 12))


def test_scaling_from_training_only_and_constant_field():
    """Future dates use the same offset and denominator regardless of length."""
    data = _data(11)
    fitted = forecast.SequentialEncoder(
        position=True, custom={"constant": lambda _: 0.1}
    ).fit(data)
    assert fitted.center == (-5, 0.1)
    assert fitted.scale == (np.sqrt(10), 1)
    history = fitted.transform(data)
    np.testing.assert_allclose(history.time_constant, 0)
    assert np.isclose(history.time_position.std(ddof=0), 1)
    assert np.isclose(history.time_position.mean(), 0)
    future = _data(4, start="2025-01-12").assign(y=np.nan)
    generated = fitted.future(future)
    pd.testing.assert_frame_equal(
        fitted.future(future.head(2)), generated.head(2)
    )
    np.testing.assert_allclose(
        generated.time_position, np.arange(6, 10) / np.sqrt(10)
    )
    assert "y" not in generated
    assert generated.known_at.eq(data.ds.max()).all()
    assert list(data) == ["ds", "y"]


@pytest.mark.parametrize(
    ("freq", "bad"), [("MS", "2025-05-02"), ("2h", "2025-01-01 09:00")]
)
def test_calendar_step_alignment(freq, bad):
    data = _data(6, freq=freq)
    encoder = forecast.SequentialEncoder(position=True, scale=False)
    fitted = encoder.fit(data.head(4), freq=freq)
    grid = data.tail(2).drop(columns="y").iloc[::-1]
    forecast_time = fitted.future(grid)
    assert list(forecast_time.time_position) == [2, 1]
    assert forecast_time.index.equals(grid.index)
    with pytest.raises(ValueError, match="grid"):
        fitted.future(grid.assign(ds=bad))


def test_preserve_later_releases_and_past_channels():
    data = _data(3)
    raw = data.assign(known_at=["2024-12-01", "2025-01-01", "2025-01-04"])
    fitted = forecast.SequentialEncoder(calendar=["weekday"]).fit(raw)
    encoded = fitted.transform(raw)
    assert list(encoded.known_at.dt.day) == [3, 3, 4]
    pd.testing.assert_series_equal(
        fitted.transform(raw, past=True).known_at, raw.known_at
    )
    with pytest.raises(ValueError, match="already exist"):
        fitted.transform(encoded)
    with pytest.raises(ValueError, match="already exist"):
        forecast.SequentialEncoder(calendar=["weekday"]).fit(encoded)


def test_backtest_refits_at_each_origin_with_bridge_and_external_features():
    """Record released history and complete future rows."""
    raw = _data()
    known = pd.Timestamp("2024-12-20")
    data = raw.assign(
        available_at=raw.ds + np.timedelta64(1, "D"), promo=3.0, known_at=known
    )
    calls = []

    def record(history, future, *, freq):
        assert freq == "D"
        calls.append((history, future))
        return future[["unique_id", "ds"]].assign(prediction=0.0)

    model = forecast.SequentialEncoder(position=True).wrap(record)
    forecast.backtest(
        data,
        {"encoded": model},
        horizon=1,
        windows=2,
        known=("promo",),
        level=None,
    )
    assert len(calls) == 2
    for count, (history, future) in enumerate(calls, 17):
        assert len(history) == count
        assert len(future) == 2
        assert history.attrs["forecast_known_at"] == (known,) * count
        assert history.attrs["forecast_releases"] == tuple(
            data.available_at.head(count)
        )
        assert future.attrs["forecast_origin"] == future.ds.max()
        assert future.promo.eq(3).all()
        steps = np.arange(count)
        np.testing.assert_allclose(
            history.time_position, (steps - steps.mean()) / steps.std()
        )
        np.testing.assert_allclose(
            future.time_position,
            ([count, count + 1] - steps.mean()) / steps.std(),
        )
        assert "known_at" not in history
    with pytest.raises(ValueError, match="known_at"):
        forecast.backtest(
            data.assign(known_at=raw.ds.max()),
            {"test": model},
            horizon=1,
            windows=1,
            known=("promo",),
        )


def test_validation_excludes_pending_labels_before_held_out_blocks():
    raw = _data(12)
    releases = raw.ds.copy()
    releases.iloc[6] = releases.iloc[8]
    data = raw.assign(available_at=releases)
    encoder = forecast.SequentialEncoder(position=True)
    fitted = encoder.fit(data, validation_windows=2, block_size=2)
    assert fitted.known_at == raw.ds.iloc[5]
    assert fitted.center == (-2.5,)
    assert np.isclose(fitted.scale[0], np.arange(6).std())
    with pytest.raises(ValueError, match="No released"):
        encoder.fit(
            data.assign(available_at=raw.ds.max()), validation_windows=1
        )
    ragged = pd.concat(
        [data.assign(unique_id="a"), data.head(10).assign(unique_id="b")]
    )
    with pytest.raises(ValueError, match="common end"):
        encoder.fit(ragged, validation_windows=1)


def test_origin_checks():
    raw = _data(4)
    data = raw.assign(available_at="2025-01-05")
    encoder = forecast.SequentialEncoder(position=True)
    with pytest.raises(ValueError, match="released"):
        encoder.fit(data)
    fitted = encoder.fit(data, origin=pd.Timestamp("2025-01-06", tz="UTC"))
    assert fitted.known_at == pd.Timestamp("2025-01-05")
    with pytest.raises(ValueError, match="observed y"):
        fitted.future(data)
    with pytest.raises(ValueError, match="timestamps"):
        fitted.transform(data.drop(columns="ds"))
    with pytest.raises(ValueError, match="timestamps"):
        encoder.fit(data.drop(columns="ds"))
    with pytest.raises(ValueError, match="callable model"):
        encoder.wrap(None)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "at least one"),
        ({"position": 1}, "booleans"),
        ({"custom": {"not valid": lambda _: 1}}, "named"),
        ({"custom": {"x": 12}}, "named"),
        ({"custom": {"x": lambda _: [1, 2]}}, "one real"),
        ({"custom": {"x": lambda _: np.nan}}, "finite"),
        ({"custom": {"x": lambda d: 1e300 * d.day}}, "statistics"),
        ({"custom": {"published_at": lambda _: 1}}, "reserved"),
        ({"cyclic": ["weekend"], "calendar": ["weekend"]}, "Duplicate"),
        ({"position": True, "custom": {"position": lambda _: 1}}, "Duplicate"),
        ({"cyclic": ["weekday", "dow"]}, "Duplicate"),
    ],
)
def test_invalid_configuration(kwargs, message):
    with pytest.raises(ValueError, match=message):
        forecast.SequentialEncoder(**kwargs).fit(_data())


def test_wrapped_regression_uses_training_rows():
    recipe = forecast.SequentialEncoder(cyclic=["weekday"], position=True)
    model = recipe.wrap(forecast.regression(calendar=False))
    result = forecast.backtest(
        _data(35), {"ridge": model}, horizon=2, windows=2
    )
    assert np.isfinite(result.prediction).all()


def test_wrapped_neural_validation():
    pytest.importorskip("torch")
    recipe = forecast.SequentialEncoder(cyclic=["weekday"], position=True)
    model = forecast.neural(
        "gru",
        context=3,
        epochs=1,
        hidden_size=4,
        calendar=False,
        validation_windows=2,
        block_size=2,
    )
    result = forecast.backtest(
        _data(), {"gru": recipe.wrap(model)}, horizon=2, windows=2
    )
    assert len(result) == 4
    assert np.isfinite(result.prediction).all()


def test_fitted_neural_past_and_known_on_unequal_histories():
    pytest.importorskip("torch")
    raw = _data()
    data = pd.concat(
        [raw.assign(unique_id="a"), raw.tail(13).assign(unique_id="b")]
    )
    known = forecast.SequentialEncoder(cyclic=["weekday"]).fit(data)
    past = forecast.SequentialEncoder(position=True).fit(data)
    observed = past.transform(known.transform(data), past=True)
    assert np.isclose(observed.time_position.mean(), 0)
    model = forecast.neural("gru", context=3, epochs=1, calendar=False)
    trained = model.fit(observed, known=known.columns, past=past.columns)
    grid = trained.future_frame(observed, horizon=2)
    future = known.future(grid)
    assert "time_position" not in future
    result = trained.predict(observed, horizon=2, future=future)
    assert len(result) == 4
    assert np.isfinite(result.prediction).all()


def test_unsafe_change_in_scale():
    def tariff(date):
        return date.day * 1e-20 if date.month == 1 else 1e300

    encoder = forecast.SequentialEncoder(custom={"tariff": tariff}).fit(_data())
    with pytest.raises(ValueError, match="Nonfinite scaled"):
        encoder.future(pd.DataFrame({"ds": ["2025-02-01"]}))
