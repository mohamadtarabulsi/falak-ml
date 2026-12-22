# SPDX-License-Identifier: SUL-1.0
"""Checks released alert evaluations against explicit window membership."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.alert_evaluation import evaluate_alerts


def _checks(flags, uid="east", freq="D"):
    dates = pd.date_range("2026-01-01", periods=len(flags), freq=freq)
    return pd.DataFrame(
        {
            "unique_id": uid,
            "ds": dates,
            "is_anomaly": flags,
            "available_at": dates + pd.Timedelta(2, "h"),
        }
    )


def test_monitor():
    """An alert one day after a point event belongs to the same window."""
    data = _checks([False] * 40).assign(y=np.arange(40, dtype=float))
    data.loc[33, "y"] += 22
    dates = data.ds
    monitor = forecast.fit_anomaly_monitor(
        data.drop(columns="is_anomaly"),
        as_of=dates[30],
        model=forecast.seasonal(1),
        window=3,
        windows=24,
        calibration=6,
        alpha=0.15,
    )
    checks = monitor.score(data, as_of=dates[39])
    labels = checks[["unique_id", "ds"]].copy()
    labels["is_anomaly"] = labels.ds.eq(dates[33])
    labels["available_at"] = labels.ds + pd.Timedelta(8, "h")
    report = evaluate_alerts(
        checks,
        labels,
        window=monitor.window,
        as_of=dates[39],
        score="anomaly_score",
    )
    combined = report.scores.iloc[0]
    assert combined.n == 7
    assert combined.tp == 3
    assert combined.fp == 1
    assert combined.precision == 0.75
    assert combined.recall == 1.0
    assert report.curves.n_scored == 7
    assert report.curves.roc_auc == pytest.approx(23 / 24)
    assert report.incidents.iloc[0].delay == pd.Timedelta(2, "h")


def test_cross_series_coverage():
    """Unequal histories, abstentions and shared alerts retain identity."""
    east = _checks([True, None, True, False, True, True, False])
    east.loc[2, "available_at"] += pd.Timedelta(4, "D")
    west = _checks([None, True, None], uid="west")
    checks = pd.concat([west, east]).assign(flag_threshold=False)
    labels = pd.concat(
        [
            _checks([True, True, False, True, False, True, False]),
            _checks([True, False, False], uid="west"),
        ]
    )
    report = evaluate_alerts(
        checks.sample(frac=1, random_state=2),
        labels.sample(frac=1, random_state=3),
        window=3,
    )
    assert report.curves is None
    assert report.scores.detector.tolist() == ["combined", "threshold"]
    assert report.scores.n_inconclusive.tolist() == [1, 0]
    assert report.scores.tp.tolist() == [3, 0]
    assert report.scores.fn.tolist() == [2, 6]
    assert report.windows.window_start.isna().sum() == 4
    events = report.incidents
    assert events.unique_id.tolist() == ["east"] * 3 + ["west"]
    assert events.length.tolist() == [2, 1, 1, 1]
    assert events.n_windows.tolist() == [2, 3, 2, 1]
    assert events.n_decisions.tolist() == [2, 3, 2, 0]
    assert events.n_alerts.tolist() == [1, 2, 1, 0]
    assert events.covered.tolist() == [True, True, True, False]
    assert events.delay.iloc[0] == pd.Timedelta(146, "h")
    assert events.delay.iloc[1] == pd.Timedelta(26, "h")
    assert events.first_alert_ds.iloc[1] == east.ds.iloc[4]
    assert pd.isna(events.delay.iloc[3])


def test_point_and_partial_support():
    """Missing annotations keep windows ungraded, even for known positives."""
    checks = _checks([False, True, True, False])
    labels = checks.loc[[0, 2, 3]].drop(columns="available_at")
    point = evaluate_alerts(checks, labels)
    assert point.scores.iloc[0].n == 3
    assert point.incidents.iloc[0].n_alerts == 1
    pooled = evaluate_alerts(checks, labels, window=2)
    assert pooled.scores.iloc[0].n_unlabeled == 3
    assert pooled.scores.iloc[0].fn == 1
    assert pooled.incidents.iloc[0].n_decisions == 1
    assert pooled.incidents.iloc[0].n_alerts == 0
    full = evaluate_alerts(checks, checks, window=4)
    assert full.scores.iloc[0].n == 1


def test_cutoff_masks_late_reviews_alerts_and_scores():
    checks = _checks([False, False, True, True, True, False, True])
    checks["score"] = [0, 0, 3, 2, 4, 0, 3]
    labels = _checks([False, False, True, False, True, False, True])
    cutoff = checks.ds.iloc[-1]
    checks.loc[2, "available_at"] = cutoff
    labels.loc[4, "available_at"] = cutoff
    checks["score"] = checks.score.astype(object)
    checks.loc[2, "score"] = "hidden"
    checks["is_anomaly"] = checks.is_anomaly.astype(object)
    checks.loc[2, "is_anomaly"] = "hidden"
    checks["flag_sensor"] = checks.is_anomaly
    labels["is_anomaly"] = labels.is_anomaly.astype(object)
    labels.loc[4, "is_anomaly"] = "hidden"
    report = evaluate_alerts(
        checks, labels, as_of=cutoff, window=2, score="score"
    )
    assert len(report.windows) == 6
    assert report.scores.n_unlabeled.tolist() == [3, 3]
    assert report.scores.n_inconclusive.tolist() == [1, 1]
    assert report.curves.roc_auc == 1.0
    assert report.curves.n_scored == 2
    assert len(report.incidents) == 1
    assert report.incidents.delay.iloc[0] == pd.Timedelta(26, "h")


def test_reference_enumeration():
    """Compare counts and earliest published alerts to explicit searches."""
    rng = np.random.default_rng(17)
    labels = _checks(rng.random(200) < 0.35, uid=3, freq="h")
    flags = rng.choice([True, False, None], 200)
    checks = _checks(flags, uid=3, freq="h")
    checks.available_at += pd.to_timedelta(
        rng.integers(100, size=200), unit="h"
    )
    for width in (1, 2, 15, 90, 200):
        report = evaluate_alerts(checks, labels, window=width, freq="h")
        for event in report.incidents.itertuples():
            overlap = checks.loc[
                (checks.ds >= event.start)
                & (checks.ds >= checks.ds.iloc[width - 1])
                & (checks.ds < event.end + pd.Timedelta(width, "h"))
            ]
            positive = overlap.loc[overlap.is_anomaly.eq(True)]
            assert event.n_windows == len(overlap)
            assert event.n_decisions == overlap.is_anomaly.count()
            assert event.n_alerts == len(positive)
            if len(positive):
                first = positive.available_at.idxmin()
                assert event.first_alert_at == checks.available_at.loc[first]
                assert event.first_alert_ds == checks.ds.loc[first]
            else:
                assert pd.isna(event.first_alert_at)


def test_short_series_and_no_incidents():
    checks = pd.concat(
        [_checks([False]), _checks([False, None, False], uid="west")]
    )
    report = evaluate_alerts(checks, checks, window=2)
    assert report.incidents.empty
    assert report.windows.is_anomaly.isna().all()


def test_invalid_inputs():
    checks = _checks([False] * 5)
    with pytest.raises(ValueError, match="scheduled"):
        evaluate_alerts(checks.drop(1), checks)
    with pytest.raises(ValueError, match="complete window"):
        evaluate_alerts(checks, checks, window=6)
    with pytest.raises(ValueError, match="No labels"):
        evaluate_alerts(checks, checks.assign(unique_id="other"))
    with pytest.raises(ValueError, match="one row"):
        evaluate_alerts(pd.concat([checks, checks]), checks)
    with pytest.raises(ValueError, match="available_at"):
        evaluate_alerts(
            checks, checks.drop(columns="available_at"), as_of="2027"
        )
    with pytest.raises(ValueError, match="Missing available_at"):
        evaluate_alerts(checks.assign(available_at=pd.NaT), checks)
    with pytest.raises(ValueError, match="numeric score"):
        evaluate_alerts(checks, checks, score="is_anomaly")
    with pytest.raises(ValueError, match="positive and negative"):
        evaluate_alerts(checks.assign(x=0), checks, score="x")
    with pytest.raises(ValueError, match="boolean"):
        evaluate_alerts(checks, checks.assign(is_anomaly=1))
