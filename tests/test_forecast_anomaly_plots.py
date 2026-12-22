# SPDX-License-Identifier: SUL-1.0
"""Inspect plotted decisions against actual forecasts and released labels."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import baselines, monitor
from falak_ml.forecast.anomaly_plots import plot_anomaly_monitor

pytest.importorskip("matplotlib")
_DATES = pd.date_range("2026-01-01", periods=30)


def _data():
    values = np.arange(30, dtype=float)
    values[26] += 50.0
    return pd.DataFrame(
        dict(
            unique_id="north",
            ds=_DATES,
            y=values,
            available_at=_DATES + pd.Timedelta(2, "h"),
        )
    )


def _fit(data, **options):
    return monitor.fit_anomaly_monitor(
        data,
        model=baselines.seasonal(1),
        as_of=_DATES[25],
        windows=18,
        calibration=4,
        alpha=0.2,
        **options,
    )


def test_decisions_projected_means_and_releases(tmp_path):
    data = _data()
    cutoff = _DATES[29]
    fitted = _fit(data, window=2)
    data.loc[28, "available_at"] = cutoff
    labels = data.iloc[[25, 26, 28, 29]].assign(
        is_anomaly=[False, True, True, True]
    )
    plot = plot_anomaly_monitor(fitted, data, as_of=cutoff, labels=labels)
    outcomes, scores, annotations = plot.axes
    np.testing.assert_allclose(
        outcomes.lines[1].get_ydata(), [25, 76, 27, np.nan]
    )
    released = fitted.residuals(data, as_of=cutoff)
    np.testing.assert_allclose(
        outcomes.lines[0].get_ydata()[:3], released.prediction
    )
    expected = fitted.score(data, as_of=cutoff)
    np.testing.assert_allclose(
        scores.lines[0].get_ydata(), expected.anomaly_score
    )
    values = expected.anomaly_score.to_numpy()
    np.testing.assert_allclose(
        scores.lines[1].get_ydata(),
        [values[:2].mean(), values[1:3].mean(), values[2], np.nan],
    )
    assert (
        len(scores.collections[0].get_offsets())
        == expected.is_anomaly.sum()
        > 0
    )
    np.testing.assert_equal(
        annotations.collections[0].get_offsets()[:, 1].filled(np.nan),
        np.array([0.0, 1.0, np.nan, np.nan]),
    )
    plot.savefig(tmp_path / "monitor.png")
    assert (tmp_path / "monitor.png").stat().st_size > 1000


@pytest.mark.parametrize("components", [True, False])
def test_explicit_series_and_detector_scope(components):
    data = _data()
    frame = pd.concat([data, data.assign(unique_id="south", y=-data.y)])
    fitted = _fit(frame, component_wise=components)
    with pytest.raises(ValueError, match="unique_id"):
        plot_anomaly_monitor(fitted, frame)
    figure = plot_anomaly_monitor(fitted, frame, unique_id="south")
    actual, scores = figure.axes
    np.testing.assert_equal(
        actual.lines[1].get_ydata(), -data.y.tail(5).to_numpy()
    )
    assert ("south" if components else "Joint") in scores.get_title(loc="left")
    assert len(scores.lines) == 1
    expected = fitted.score(frame)
    if components:
        expected = expected.loc[expected.unique_id == "south"]
    np.testing.assert_allclose(
        scores.lines[0].get_ydata(), expected.anomaly_score
    )


def test_bad_monitor_and_label_inputs():
    data = _data()
    with pytest.raises(ValueError, match="AnomalyMonitor"):
        plot_anomaly_monitor(object(), data)
    fitted = _fit(data)
    labels = data.assign(is_anomaly=True)
    with pytest.raises(ValueError, match="unique_id"):
        plot_anomaly_monitor(
            fitted, data, labels=labels.assign(unique_id="else")
        )
    with pytest.raises(ValueError, match="available_at"):
        plot_anomaly_monitor(
            fitted, data, labels=labels.assign(available_at=pd.NaT)
        )
