# SPDX-License-Identifier: SUL-1.0
"""Check plotted values, cutoffs and labels on real and hand-built forecasts."""

import io

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import plot_forecast

pytest.importorskip("matplotlib")


def _history():
    return pd.DataFrame(
        {"ds": pd.date_range("2025-01-01", periods=48), "y": np.arange(48)}
    )


def _predictions():
    return pd.DataFrame(
        {
            "unique_id": "series",
            "origin": "2025-02-18",
            "ds": pd.date_range("2025-02-18", periods=3),
            "model": "test",
            "horizon": [1, 2, 3],
            "prediction": [48, 49, 50],
        }
    )


def _lines(axis):
    return {line.get_label(): line for line in axis.lines}


def test_predictor_saved(tmp_path):
    """Restores fitted state and draws aligned actuals and calibrated bounds."""
    data = _history()
    train = data.iloc[:-3]
    path = tmp_path / "model"
    predictor = forecast.Predictor(3).fit(
        train,
        models={"ridge": forecast.regression(lags=(1, 7))},
        windows=2,
        step=1,
        calibration_windows=9,
    )
    predictor.save(path)
    fitted = forecast.Predictor.load(path)
    rows = fitted.predict_intervals(level=0.8)
    held = data.iloc[[-1, -3]]
    figure = plot_forecast(
        forecast.prepare(train), rows, actuals=held, max_history=4
    )
    (axis,) = figure.axes
    lines = _lines(axis)
    np.testing.assert_equal(lines["Observed"].get_ydata(), [41, 42, 43, 44])
    np.testing.assert_equal(lines["Held out"].get_ydata(), [45, np.nan, 47])
    np.testing.assert_allclose(lines["Forecast"].get_ydata(), rows.prediction)
    assert lines["Origin"].get_xdata()[0] == data.ds.iloc[-3]
    assert axis.collections[0].get_label() == "Interval"
    output = io.BytesIO()
    figure.savefig(output, format="png")
    assert output.getvalue().startswith(b"\x89PNG")
    quantiles = fitted.predict_quantiles(quantiles=(0.1, 0.5, 0.9))
    figure = plot_forecast(train, quantiles)
    median = quantiles.loc[quantiles["quantile"] == 0.5, "prediction"]
    np.testing.assert_allclose(
        _lines(figure.axes[0])["Median"].get_ydata(), median
    )


def test_backtest_selection():
    """Never overlays forecasts from different cutoffs for the same date."""
    history = _history()
    data = pd.concat(
        [
            history.assign(unique_id=1),
            history.assign(unique_id=2, y=history.y + 100),
        ]
    )
    rows = forecast.backtest(
        data,
        models={"week": forecast.seasonal(7), "last": forecast.seasonal(1)},
        windows=5,
        horizon=3,
        step=1,
        level=0.8,
    )
    with pytest.raises(ValueError, match="model="):
        plot_forecast(data, rows)
    figure = plot_forecast(data, rows.iloc[::-1], ids=[2, 1], model="week")
    assert len(figure.axes) == 2
    for axis, key in zip(figure.axes, (2, 1)):
        assert axis.get_title(loc="left").startswith(str(key))
        lines = _lines(axis)
        expected = np.arange(45, 48) + (key - 1) * 100
        np.testing.assert_equal(lines["Forecast"].get_ydata(), expected - 7)
        np.testing.assert_equal(lines["Held out"].get_ydata(), expected)
        assert lines["Origin"].get_xdata()[0] == rows.origin.max()
        assert lines["Observed"].get_ydata()[-1] == expected[0] - 1
    figure = plot_forecast(
        data,
        rows,
        model="last",
        ids=[1],
        origin=rows.origin.min(),
        show_actuals=False,
        max_history=None,
    )
    (axis,) = figure.axes
    assert not axis.collections
    lines = _lines(axis)
    assert "Held out" not in lines
    np.testing.assert_equal(lines["Forecast"].get_ydata(), [40, 40, 40])
    np.testing.assert_equal(lines["Observed"].get_ydata(), np.arange(41))


def test_late_release_and_train_end():
    """A label published exactly at the cutoff must remain hidden."""
    data = _history()
    data["available_at"] = data["ds"]
    data.loc[45, "available_at"] = pd.Timestamp("2025-02-18")
    data.index = np.zeros(len(data))
    rows = _predictions().assign(train_end="2025-02-16")
    original = rows.copy()
    figure = plot_forecast(
        data, rows, origin="2025-02-17T19:00:00-05:00", max_history=3
    )
    lines = _lines(figure.axes[0])
    np.testing.assert_equal(lines["Observed"].get_ydata(), [43, 44, np.nan, 46])
    assert "Held out" not in lines
    pd.testing.assert_frame_equal(rows, original)


def test_samples_and_noncentral_quantiles():
    """Computes per-date sample quantiles and avoids fabricating medians."""
    rows = _predictions()
    values = pd.concat(
        [
            rows.assign(sample=i, prediction=rows.prediction + i)
            for i in range(4)
        ]
    )
    axis = plot_forecast(_history(), values).axes[0]
    assert axis.collections[0].get_label() == "Q0.1 – Q0.9"
    np.testing.assert_equal(
        _lines(axis)["Median"].get_ydata(), [49.5, 50.5, 51.5]
    )
    values = values.assign(quantile=(values["sample"] + 1) / 10).drop(
        columns="sample"
    )
    axis = plot_forecast(_history(), values).axes[0]
    lines = _lines(axis)
    assert "Median" not in lines
    np.testing.assert_equal(lines["Q0.1"].get_ydata(), [48, 49, 50])
    np.testing.assert_equal(lines["Q0.4"].get_ydata(), [51, 52, 53])
    with pytest.raises(ValueError, match="nondecreasing"):
        plot_forecast(_history(), values.assign(prediction=-values.prediction))


def test_one_step_interval():
    """Ensures a zero-width horizontal interval shows a vertical bar."""
    rows = _predictions().iloc[:1].assign(lower=42, upper=55)
    axis = plot_forecast(_history(), rows).axes[0]
    segment = axis.collections[-1].get_segments()[0]
    np.testing.assert_equal(segment[:, 1], [42, 55])


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"max_history": 0}, "max_history"),
        ({"show_actuals": 1}, "show_actuals"),
        ({"origin": "2025-02-05"}, "No forecasts"),
        ({"ids": ["unknown"]}, "No forecasts"),
        ({"ids": "series"}, "sequence"),
        ({"ids": ["series", "series"]}, "distinct"),
    ],
)
def test_invalid_options(options, error):
    with pytest.raises(ValueError, match=error):
        plot_forecast(_history(), _predictions(), **options)


def test_invalid_data():
    """Rejects ambiguous timelines, bounds and inconsistent held-out labels."""
    data, rows = _history(), _predictions()
    with pytest.raises(ValueError, match="nonempty"):
        plot_forecast(data, rows.iloc[:0])
    with pytest.raises(ValueError, match="Duplicate observations"):
        plot_forecast(pd.concat([data, data]), rows)
    with pytest.raises(ValueError, match="precedes ds"):
        plot_forecast(data.assign(available_at="2024-01-01"), rows)
    with pytest.raises(ValueError, match="Missing history"):
        plot_forecast(data, rows.assign(unique_id="other"))
    with pytest.raises(ValueError, match="No released"):
        plot_forecast(data.assign(available_at="2025-02-18"), rows)
    with pytest.raises(ValueError, match="train_end"):
        plot_forecast(data, rows.assign(train_end=rows.origin))
    with pytest.raises(ValueError, match="increase"):
        plot_forecast(data, rows.assign(horizon=[3, 1, 2]))
    with pytest.raises(ValueError, match="Lower bound"):
        plot_forecast(data, rows.assign(lower=3, upper=1))
    actuals = rows[["ds"]].assign(y=42)
    with pytest.raises(ValueError, match="disagree"):
        plot_forecast(data, rows.assign(actual=2), actuals=actuals)
