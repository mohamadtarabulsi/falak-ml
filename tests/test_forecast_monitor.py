# SPDX-License-Identifier: SUL-1.0
"""Exercise rolling forecasts, masked filters and joint window detectors."""

import functools

import numpy as np
import pandas as pd
import pytest
from sklearn import base

from falak_ml.forecast import baselines
from falak_ml.forecast import filtering
from falak_ml.forecast import monitor

_DATES = pd.date_range("2026-01-01", periods=30)
_FIT = dict(as_of=_DATES[25], calibration=4, windows=18, alpha=0.2)
_SIGNALS = dict(
    as_of=_DATES[10], calibration=2, alpha=0.4, window=2, columns=["signal"]
)


def _panel():
    x = np.arange(len(_DATES), dtype=float)
    data = pd.DataFrame(
        dict(
            unique_id="north",
            ds=_DATES,
            available_at=_DATES + pd.Timedelta(2, "h"),
            y=x,
        )
    )
    return pd.concat([data, data.assign(unique_id="south", y=-x)])


def _signals():
    return pd.DataFrame(
        dict(
            ds=_DATES,
            available_at=_DATES,
            unique_id="sensor",
            signal=np.arange(len(_DATES), dtype=float),
        )
    )


def test_joint_forecast_detection():
    data = _panel()
    fit = monitor.fit_anomaly_monitor(
        data[data.ds < _FIT["as_of"]], model=baselines.seasonal(1), **_FIT
    )
    changed = data.copy()
    changed.loc[(data.ds == _DATES[27]) & (data.unique_id == "south"), "y"] = 99
    report = fit.score(changed.sample(frac=1, random_state=1))
    assert report.ds.tolist() == list(_DATES[25:])
    assert report.is_anomaly.tolist() == [False, False, True, True, False]
    assert report.p_value.tolist() == [1, 1, 0.2, 0.2, 1]
    rows = fit.residuals(changed)
    shock = rows[(rows.ds == _DATES[27]) & (rows.unique_id == "south")]
    assert shock.residual.tolist() == [125.0]
    assert shock.prediction.tolist() == [-26.0]


def test_delayed_signal_never_enters_forecasts_early():
    data = _panel()
    late = (data.ds == _DATES[24]) & (data.unique_id == "north")
    data.loc[late, "available_at"] = _DATES[28]
    fit = monitor.fit_anomaly_monitor(
        data, model=baselines.seasonal(1), horizon=2, window=3, **_FIT
    )
    changed = data.copy()
    changed.loc[late, "y"] = 1e7
    rows = fit.residuals(changed)
    assert rows.origin.unique().tolist() == list(_DATES[25:29])
    assert rows[rows.unique_id == "south"].prediction.tolist() == [-23.0] * 4
    assert rows[rows.unique_id == "north"].prediction.tolist() == [23.0] * 4
    before = fit.score(changed, as_of=_DATES[28])
    assert before.is_anomaly.isna().tolist() == [True, False]
    assert pd.isna(before.available_at.iloc[0])
    pd.testing.assert_frame_equal(before, fit.score(data, as_of=_DATES[28]))
    assert fit.score(changed).available_at.iloc[0] == _DATES[28]
    assert fit.score(changed).is_anomaly.iloc[0]


def test_release_cutoff_is_exclusive():
    frame = _panel()
    fit = monitor.fit_anomaly_monitor(
        frame, model=baselines.seasonal(1), **_FIT
    )
    now = _DATES[25] + pd.Timedelta(2, "h")
    assert fit.residuals(frame, as_of=now).empty
    assert fit.score(frame, as_of=now).is_anomaly.isna().all()
    assert len(fit.residuals(frame, as_of=now + pd.Timedelta(1, "s"))) == 2


def test_filter_is_masked_over_unpublished_block():
    data = _panel()
    data.available_at += pd.Timedelta(1, "D")
    seen = []

    def smooth(values):
        seen.append(values.copy())
        return filtering.moving_average_filter(values, window=5)

    fit = monitor.fit_anomaly_monitor(
        data,
        filter_fn=smooth,
        method="wasserstein",
        max_history=5,
        horizon=2,
        window=2,
        **_FIT,
    )
    result = fit.score(data)
    assert result.origin.tolist() == list(_DATES[25:29])
    assert result.anomaly_score.tolist() == pytest.approx([0] * 4)
    rows = fit.residuals(data)
    assert rows[rows.unique_id == "north"].residual.tolist() == [3.5] * 4
    assert len(seen) == 18 + 5 + 4
    for frame in seen:
        assert frame.shape == (8, 2)
        assert frame.iloc[-3:].isna().all().all()
        assert frame.iloc[:-3].notna().all().all()


def test_known_inputs_and_revisions():
    data = _panel()
    data["holiday"] = data.ds.dt.day % 2
    data["known_at"] = _DATES[0] - pd.Timedelta(2, "D")

    def model(history, future, **_kwargs):
        assert "y" not in future
        assert history.ds.max() < future.ds.min()
        return future[["unique_id", "ds"]].assign(prediction=future.holiday)

    fit = monitor.fit_anomaly_monitor(
        data, model=model, known=["holiday"], method="kmeans", **_FIT
    )
    assert fit.score(data).anomaly_score.notna().all()
    changed = data.copy()
    changed.loc[data.ds == _DATES[12], "holiday"] = 4
    with pytest.raises(ValueError, match="History changed"):
        fit.score(changed)
    changed = data.copy()
    changed.loc[data.ds == _DATES[26], "known_at"] = _DATES[26]
    with pytest.raises(ValueError, match="known|available"):
        fit.residuals(changed)


def test_monitor_validates_use():
    data = _panel()
    smooth = functools.partial(filtering.moving_average_filter, window=3)
    model = baselines.seasonal(1)
    with pytest.raises(ValueError, match="exactly one"):
        monitor.fit_anomaly_monitor(data, model=model, filter_fn=smooth, **_FIT)
    with pytest.raises(ValueError, match="exactly one"):
        monitor.fit_anomaly_monitor(data, **_FIT)
    with pytest.raises(ValueError, match="Known covariates"):
        monitor.fit_anomaly_monitor(
            data.assign(temp=3, known_at=_DATES[0]),
            filter_fn=smooth,
            known=["temp"],
            **_FIT,
        )
    with pytest.raises(ValueError, match="FilterResult"):
        monitor.fit_anomaly_monitor(data, filter_fn=lambda x: x, **_FIT)
    with pytest.raises(ValueError, match="Insufficient history"):
        monitor.fit_anomaly_monitor(data, as_of=_DATES[5], model=model)
    with pytest.raises(ValueError, match="estimator"):
        monitor.fit_anomaly_monitor(data, model=model, estimator=1, **_FIT)
    with pytest.raises(ValueError, match="clusters"):
        monitor.fit_anomaly_monitor(
            data, model=model, method="wasserstein", clusters=2, **_FIT
        )
    fit = monitor.fit_anomaly_monitor(data, model=model, **_FIT)
    with pytest.raises(ValueError, match="later"):
        fit.score(data, as_of=_DATES[24])
    with pytest.raises(ValueError, match="No post-fit"):
        fit.score(data[data.ds < _DATES[25]])
    with pytest.raises(ValueError, match="History changed"):
        fit.score(data.assign(y=data.y + 1))


def test_transport_uses_unique_training_endpoints():
    signals = _signals()
    signals = pd.concat(
        [signals, signals.assign(unique_id="other", signal=-9 * signals.signal)]
    )
    detector = monitor.fit_window_detector(signals, **_SIGNALS)
    # Windows ending at 8 and 9 calibrate. Endpoint 7 is part of the
    # first calibration window, leaving endpoints 1 through 6 for fitting.
    assert detector.n_history == 6
    first = detector.score(signals).iloc[0]
    spread = np.std(np.arange(1, 7))
    assert first.anomaly_score == pytest.approx((9.5 - 3.5) / spread)
    assert first.p_value == pytest.approx(1 / 3)
    assert first.is_anomaly


class _Euclidean(base.BaseEstimator):
    """A cloneable outlier estimator with larger scores for rarer inputs."""

    def fit(self, values):
        self.center = values.mean(axis=0)
        return self

    def decision_function(self, values):
        return np.linalg.norm(values - self.center, axis=1)


class _Broken(_Euclidean):
    def decision_function(self, values):
        return np.full(len(values), np.nan)


def test_estimator_is_cloned_and_calibrated_separately():
    estimator = _Euclidean()
    inputs = _signals()
    fitted = monitor.fit_window_detector(
        inputs, method="pyod", estimator=estimator, **_SIGNALS
    )
    assert not hasattr(estimator, "center")
    assert fitted.n_history == 6
    scores = fitted.score(inputs)
    expected = 6.5 * np.sqrt(2) / np.std(np.arange(1, 7))
    assert scores.anomaly_score.iloc[0] == pytest.approx(expected)
    assert scores.is_anomaly.all()


@pytest.mark.parametrize(
    "options, message",
    [
        (dict(method="centroid"), "wasserstein"),
        (dict(estimator=1), "only to pyod"),
        (dict(method="pyod", estimator=1), "cloneable"),
        (dict(method="pyod", estimator=_Broken()), "finite scores"),
        (dict(calibration=10), "Insufficient complete"),
        (dict(calibration=7), "at least two"),
        (dict(alpha=0.1), "Increase calibration"),
    ],
)
def test_detector_rejects_bad_configurations(options, message):
    with pytest.raises(ValueError, match=message):
        monitor.fit_window_detector(_signals(), **(_SIGNALS | options))
