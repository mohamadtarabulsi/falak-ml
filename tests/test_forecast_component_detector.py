# SPDX-License-Identifier: SUL-1.0
"""Validate per-stream windows against independent calibrations and releases."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base

from falak_ml import forecast
from falak_ml.forecast import baselines

_DATES = pd.date_range("2026-01-01", periods=30)
_OPTIONS = dict(as_of=_DATES[24], calibration=4, alpha=0.2, window=3)
_SIGNALS = ["temperature", "pressure"]


def _frame():
    x = np.arange(len(_DATES), dtype=float)
    a = pd.DataFrame(
        dict(
            unique_id="a",
            ds=_DATES,
            available_at=_DATES + pd.Timedelta(2, "h"),
            temperature=x,
            pressure=x % 5,
        )
    )
    b = a.assign(unique_id="b", temperature=x**2, pressure=np.sin(x))
    return pd.concat([a, b], ignore_index=True)


class _Outlier(base.BaseEstimator):
    """A cloneable scorer with a separate fitted origin in every window."""

    def fit(self, x):
        """Stores the coordinate-wise median of training windows."""
        self.center_ = np.median(x, axis=0)
        return self

    def decision_function(self, x):
        """Scores the squared distance from that median."""
        return np.sum((x - self.center_) ** 2, axis=1)


@pytest.mark.parametrize(
    "options",
    [
        dict(method="mahalanobis"),
        dict(method="kmeans", clusters=3),
        dict(method="wasserstein"),
        dict(method="pyod", estimator=_Outlier()),
    ],
)
def test_same_as_independent_calibrations(options):
    data = _frame().sample(frac=1, random_state=123)
    detector = forecast.fit_component_detector(
        data, columns=_SIGNALS, **_OPTIONS, **options
    )
    assert isinstance(detector, forecast.ComponentDetector)
    assert detector.method == options["method"]
    assert detector.alpha == 0.2
    assert detector.as_of == _OPTIONS["as_of"]
    summary = detector.summary()
    assert summary.n_history.tolist() == [16] * 4
    assert summary.n_calibration.tolist() == [4] * 4
    assert summary.unique_id.tolist() == ["a", "a", "b", "b"]
    assert summary.signal.tolist() == _SIGNALS * 2
    fit = forecast.fit_joint_detector
    if options["method"] in ("pyod", "wasserstein"):
        fit = forecast.fit_window_detector
    expected = []
    for series in ("a", "b"):
        rows = data[data.unique_id.eq(series)]
        for name in _SIGNALS:
            member = fit(rows, columns=[name], **_OPTIONS, **options)
            scored = member.score(rows)
            expected.append(scored.assign(unique_id=series, signal=name))
    expected = pd.concat(expected).sort_values(
        "ds", kind="stable", ignore_index=True
    )
    pd.testing.assert_frame_equal(detector.score(data), expected)
    assert not hasattr(options.get("estimator"), "center_")


def test_incomplete_windows_abstain_individually_and_resume():
    data = _frame()
    detector = forecast.fit_component_detector(
        data, columns=_SIGNALS, **_OPTIONS
    )
    baseline = detector.score(data)
    data.loc[25, "temperature"] = np.nan
    data = data.drop(index=56)
    result = detector.score(data)
    missing = (
        result.unique_id.eq("a")
        & result.signal.eq("temperature")
        & result.ds.between(_DATES[25], _DATES[27])
    ) | (result.unique_id.eq("b") & result.ds.between(_DATES[26], _DATES[28]))
    assert missing.sum() == 9
    for column in ("is_anomaly", "available_at", "anomaly_score", "p_value"):
        assert result[column].isna().equals(missing)
    pd.testing.assert_frame_equal(result[~missing], baseline[~missing])


def test_fit_and_score_ignore_unreleased_signals():
    data = _frame()
    data.loc[20, "available_at"] = _DATES[24]
    data.loc[26, "available_at"] = _DATES[29]
    fit = forecast.fit_component_detector(data, columns=_SIGNALS, **_OPTIONS)
    # Fewer earlier windows remain for training in the slow series.
    assert fit.summary().n_history.tolist() == [13, 13, 16, 16]
    poisoned = data.copy()
    poisoned.loc[[20, 26], "pressure"] = np.inf
    frozen = forecast.fit_component_detector(
        poisoned, columns=_SIGNALS, **_OPTIONS
    )
    pd.testing.assert_frame_equal(fit.score(data), frozen.score(data))
    poisoned.loc[20, "pressure"] = data.loc[20, "pressure"]
    current = fit.score(poisoned, as_of=_DATES[29])
    pd.testing.assert_frame_equal(current, fit.score(data, as_of=_DATES[29]))
    assert current.available_at.isna().equals(
        current.unique_id.eq("a") & current.ds.ge(_DATES[26])
    )
    assert current.ds.max() == _DATES[28]
    latest = fit.score(data)
    delayed = latest.unique_id.eq("a") & latest.ds.between(
        _DATES[26], _DATES[28]
    )
    assert latest[delayed].available_at.eq(_DATES[29]).all()


def test_gaps_during_fit_change_only_the_affected_calibration():
    data = _frame()
    original = forecast.fit_component_detector(
        data, columns=_SIGNALS, **_OPTIONS
    )
    data.loc[20, "temperature"] = np.nan
    revised = forecast.fit_component_detector(
        data, columns=_SIGNALS, **_OPTIONS
    )
    assert revised.summary().n_history.tolist() == [13, 16, 16, 16]
    scores = revised.score(data)
    others = scores.unique_id.ne("a") | scores.signal.ne("temperature")
    pd.testing.assert_frame_equal(scores[others], original.score(data)[others])


def test_replay_requires_a_known_series_and_later_cutoff():
    data = _frame()
    fit = forecast.fit_component_detector(data, columns=_SIGNALS, **_OPTIONS)
    assert fit.score(data[data.ds < fit.as_of]).empty
    with pytest.raises(ValueError, match="Unexpected series"):
        fit.score(data[data.unique_id.eq("a")].assign(unique_id="new"))
    with pytest.raises(ValueError, match="later"):
        fit.score(data, as_of=fit.as_of)


def test_sparse_component_is_identified():
    data = _frame()
    data.loc[data.unique_id.eq("b"), "pressure"] = np.nan
    with pytest.raises(
        ValueError, match="Series 'b', signal 'pressure'.*Insufficient"
    ):
        forecast.fit_component_detector(data, columns=_SIGNALS, **_OPTIONS)


@pytest.mark.parametrize(
    "options, error",
    [
        (dict(method="wasserstein", clusters=2), "clusters"),
        (dict(method="mahalanobis", estimator=_Outlier()), "estimator"),
        (dict(method="pyod"), "cloneable"),
    ],
)
def test_incompatible_settings(options, error):
    with pytest.raises(ValueError, match=error):
        forecast.fit_component_detector(
            _frame(), columns=_SIGNALS, **_OPTIONS, **options
        )


def test_monitor_detects_a_series_specific_shock():
    data = _frame().drop(columns=_SIGNALS)
    data["y"] = np.r_[np.arange(30), -np.arange(30)]
    data.loc[57, "y"] = 99
    frozen = forecast.fit_anomaly_monitor(
        data,
        model=baselines.seasonal(1),
        windows=18,
        calibration=4,
        alpha=0.2,
        as_of=_DATES[25],
        component_wise=True,
    )
    scores = frozen.score(data)
    assert scores.signal.eq("residual").all()
    assert len(scores) == 10
    assert scores.loc[scores.unique_id.eq("a"), "p_value"].eq(1).all()
    b = scores[scores.unique_id.eq("b")]
    assert b.p_value.tolist() == [1, 1, 0.2, 0.2, 1]
    assert b.is_anomaly.tolist() == [False, False, True, True, False]
    data.loc[1, "y"] = 99
    with pytest.raises(ValueError, match="History changed"):
        frozen.score(data)
    with pytest.raises(ValueError, match="component_wise"):
        forecast.fit_anomaly_monitor(
            data,
            as_of=_DATES[25],
            model=baselines.seasonal(1),
            component_wise="yes",
        )
