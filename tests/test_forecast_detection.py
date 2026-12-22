# SPDX-License-Identifier: SUL-1.0
"""Exercises detector calibration, release cutoffs, voting and scoring."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.detection import Detector, detect, detection_scores


def _stream(values):
    dates = pd.date_range("2024-01-01", periods=len(values))
    return pd.DataFrame(
        {"unique_id": "a", "ds": dates, "available_at": dates, "risk": values}
    )


def _past(errors):
    rows = _stream(errors)
    return rows.assign(
        model="last", origin=rows.ds, horizon=1, prediction=0.0, actual=errors
    )


def test_runner_backtest_matches_an_independent_calibration_loop():
    """Compare with brute force across series, horizons and model names."""
    dates = pd.date_range("2024-01-01", periods=20)
    series = pd.concat(
        [
            pd.DataFrame(
                {"unique_id": str(i), "ds": dates, "y": i * dates.day**2}
            )
            for i in [1, 20]
        ],
        ignore_index=True,
    )
    past = forecast.backtest(
        series,
        {"a": forecast.seasonal(1), "b": forecast.seasonal(2)},
        horizon=3,
        step=1,
        windows=9,
    )
    rules = {"spike": Detector("quantile", 0.5, min_history=2)}
    checks = detect(past.sample(frac=1, random_state=8), rules, model="a")
    assert len(checks) == 22
    for row in checks.itertuples():
        subset = past[
            (past.model == "a")
            & (past.unique_id == row.unique_id)
            & (past.horizon == row.horizon)
            & (past.available_at < row.origin)
        ]
        assert row.n_history_spike == len(subset)
        if len(subset) < 2:
            assert row.is_anomaly is pd.NA
        else:
            threshold = (subset.actual - subset.prediction).abs().median()
            assert row.threshold_spike == threshold
            assert row.is_anomaly == (
                abs(row.actual - row.prediction) > threshold
            )


def test_late_releases_cannot_enter_earlier_thresholds():
    rows = _past([1, 1000, 3, 5, 7, 9])
    rows.loc[1, "available_at"] = rows.ds[4]
    rules = {"jump": Detector("quantile", 0.5, min_history=1, window=2)}
    checks = detect(rows, rules, model="last")
    np.testing.assert_allclose(
        checks.threshold_jump, [np.nan, 1, 1, 2, 4, 503.5]
    )
    rows.loc[1, "actual"] = -30000
    early = detect(rows, rules, model="last", as_of=rows.ds[4])
    pd.testing.assert_frame_equal(
        early, checks.loc[[0, 2, 3]].reset_index(drop=True)
    )
    assert detect(rows, rules, model="last", as_of=rows.ds[0]).empty


@pytest.mark.parametrize(
    ("rule", "threshold"),
    [
        (Detector("iqr", min_history=4), 4.5 + 1.5 * (4.5 - 1.75)),
        (Detector("mad", min_history=4), 3 + 3 * 1.4826 * 1.5),
        (Detector("quantile", 0.75, min_history=4), 4.5),
    ],
)
def test_empirical_thresholds(rule, threshold):
    rows = _past([1, -2, 4, -6, 20])
    checks = detect(rows, {"jump": rule}, model="last")
    assert checks.is_anomaly.isna().sum() == 4
    assert checks.is_anomaly.iloc[-1]
    assert checks.threshold_jump.iloc[-1] == pytest.approx(threshold)


def test_forest_matches_single_method_and_abstains_on_constant_history():
    rows = _past([0, 0, 1, -1, 0, 100])
    checks = detect(
        rows,
        {
            "forest": Detector(
                "isolation_forest", score="residual", min_history=2
            )
        },
        model="last",
    )
    single = forecast.anomalies(
        rows, model="last", method="isolation_forest", min_history=2
    )
    assert checks.flag_forest.iloc[2] is pd.NA
    np.testing.assert_allclose(checks.score_forest, single.anomaly_score)
    np.testing.assert_allclose(checks.threshold_forest, single.threshold)
    pd.testing.assert_series_equal(checks.is_anomaly, single.is_anomaly)


def test_signed_thresholds_and_boundaries():
    checks = detect(
        _past([-3, -2, 0, 2, 3]),
        {
            "up": Detector("fixed", 2, score="residual"),
            "down": Detector("fixed", 2, score="shortfall"),
        },
        model="last",
        vote="any",
    )
    assert checks.flag_up.tolist() == [False] * 4 + [True]
    assert checks.flag_down.tolist() == [True] + [False] * 4
    assert checks.is_anomaly.tolist() == [True, False, False, False, True]


@pytest.mark.parametrize(
    ("vote", "expected"),
    [
        ("any", [True, pd.NA, True, True, False]),
        ("all", [pd.NA, False, False, True, False]),
        ("majority", [True, False, pd.NA, True, False]),
        (2, [True, False, pd.NA, True, False]),
    ],
)
def test_abstentions_and_missing_stream_values(vote, expected):
    rows = _stream([1, 0, None, 2, 0]).assign(
        b=[1, 0, 1, 1, 0], c=[None, None, 0, 1, 0]
    )
    checks = detect(
        rows,
        {col: Detector("fixed", 0, column=col) for col in ("risk", "b", "c")},
        vote=vote,
    )
    assert checks.n_available.tolist() == [2, 2, 2, 3, 3]
    assert checks.n_votes.tolist() == [2, 0, 1, 3, 0]
    assert checks.is_anomaly.tolist() == expected
    assert {"actual", "prediction", "model"}.isdisjoint(checks)


def test_window_counts_valid_releases_only():
    rows = _stream([0, 2, None, 6, 3, 1])
    checks = detect(
        rows,
        {
            "r": Detector(
                "quantile", 0.5, column="risk", min_history=2, window=2
            )
        },
    )
    assert checks.n_history_r.tolist() == [0, 1, 2, 2, 2, 2]
    np.testing.assert_allclose(checks.threshold_r, [np.nan] * 3 + [1, 4, 4.5])


def test_scores_align_labels_ignore_missing_and_report_coverage():
    rows = _stream([0, 0, 0, 1, 1, None, 0])
    checks = detect(rows, {"r": Detector("fixed", 0, column="risk")})
    labels = rows[["unique_id", "ds"]].assign(
        is_anomaly=[True, False, False, True, False, True, False]
    )
    result = detection_scores(checks, labels.iloc[-2::-1]).set_index("detector")
    assert result.index.tolist() == ["combined", "r"]
    for row in result.itertuples():
        assert (row.tp, row.fp, row.fn, row.tn) == (1, 1, 1, 2)
        assert (row.n, row.n_unlabeled, row.n_inconclusive) == (5, 1, 1)
        assert row.coverage == 5 / 6
        assert row.precision == row.recall == row.f1 == 0.5
        assert row.false_positive_rate == 1 / 3
    result = detection_scores(checks, labels.iloc[:0])
    assert result.coverage.isna().all()
    assert result.recall.isna().all()
    assert result.n_unlabeled.tolist() == [7, 7]


@pytest.mark.parametrize(
    "settings",
    [
        {"method": "unknown"},
        {"method": "fixed"},
        {"method": "fixed", "cutoff": 1, "window": 10},
        {"cutoff": float("inf")},
        {"method": "fixed", "cutoff": 10**1000},
        {"method": "fixed", "cutoff": 2**53 + 1},
        {"cutoff": True},
        {"cutoff": 1.1},
        {"method": "mad", "cutoff": -1},
        {"method": "isolation_forest", "cutoff": 0.7},
        {"method": "isolation_forest", "min_history": 1},
        {"window": 10},
        {"column": " "},
        {"column": "risk", "score": "absolute"},
        {"score": "other"},
    ],
)
def test_invalid_detector(settings):
    with pytest.raises(ValueError):
        Detector(**settings)


def test_reject_invalid_inputs_and_overflow():
    rows = _stream([1, 2])
    rules = {"r": Detector(column="risk")}
    for invalid in [
        None,
        rows.iloc[:0],
        rows.drop(columns="ds"),
        rows.drop(columns="risk"),
        rows.assign(score_r=2),
        rows.assign(risk=np.inf),
    ]:
        with pytest.raises(ValueError):
            detect(invalid, rules)
    for invalid in [
        {},
        {"r": None},
        {"combined": Detector()},
        {"r": Detector()},
    ]:
        with pytest.raises(ValueError):
            detect(rows, invalid)
    for vote in ["sometimes", 2, True]:
        with pytest.raises(ValueError):
            detect(rows, rules, vote=vote)
    forecasts = _past([1e308, 0])
    with pytest.raises(ValueError, match="Specify model"):
        detect(forecasts, rules)
    with pytest.raises(ValueError, match="overflow"):
        detect(
            forecasts.assign(prediction=-1e308), {"r": Detector()}, model="last"
        )
    with pytest.raises(ValueError, match="Duplicate targets"):
        detect(
            forecasts.assign(ds=rows.ds[1], available_at=rows.ds[1], actual=0),
            rules,
            model="last",
        )


def test_bad_annotation_keys_and_types():
    rows = _stream([1, 2])
    checks = detect(rows, {"r": Detector(column="risk")})
    for labels in [
        rows,
        checks.assign(unique_id="none"),
        checks.assign(ds=["2024", "2025"]),
        checks.assign(is_anomaly=[1, 0]),
        pd.concat([checks, checks]),
    ]:
        with pytest.raises(ValueError):
            detection_scores(checks, labels)
    with pytest.raises(ValueError, match="Invalid detector"):
        detection_scores(checks.assign(flag_combined=True), checks)


def test_no_observations_or_no_releases():
    rows = _stream([None, None])
    rules = {"r": Detector(column="risk")}
    assert detect(rows, rules).is_anomaly.isna().all()
    empty = detect(rows, rules, as_of=rows.ds[0])
    assert empty.empty
    assert detection_scores(empty, empty).n.sum() == 0


def test_window_on_user_scores_and_simultaneous_releases():
    rows = _stream([9, 8, 100, 2, 1])
    rows.loc[2, "available_at"] = rows.ds[4]
    rules = {"r": Detector("quantile", 0.5, column="risk", min_history=1)}
    original = detect(rows, rules)
    changed = detect(rows.assign(risk=[9, 8, 100000, 2, 1]), rules)
    np.testing.assert_allclose(original.threshold_r, changed.threshold_r)
    assert original.n_history_r.tolist() == [0, 1, 2, 2, 3]
    assert original.threshold_r.iloc[-1] == 8


def test_existing_interval_flags_can_be_scored():
    past = _past([1, -2, 4]).assign(lower=-2, upper=2)
    checks = forecast.anomalies(past, model="last")
    labels = past[["unique_id", "ds"]].assign(is_anomaly=[False, False, True])
    result = detection_scores(checks, labels)
    assert result.detector.tolist() == ["combined"]
    assert result.f1.tolist() == [1]
