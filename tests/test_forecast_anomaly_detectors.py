# SPDX-License-Identifier: SUL-1.0
"""Checks fixed-reference anomaly decisions and labeled evaluations."""

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble
from sklearn import neighbors

from falak_ml.forecast import anomaly


def _rows() -> pd.DataFrame:
    """One series with signed errors and two out-of-sample forecasts."""
    dates = pd.date_range("2025-01-01", periods=43)
    return pd.DataFrame(
        {
            "model": "lag",
            "unique_id": "x",
            "horizon": 1,
            "ds": dates,
            "origin": dates,
            "available_at": dates,
            "actual": np.r_[np.arange(-20, 21), 200, 0].astype(float),
            "prediction": 0.0,
        }
    )


def _fit(rows, **kwargs):
    """Fits using the first 41 dates when all releases are timely."""
    return anomaly.fit_anomaly_detector(
        rows, model="lag", as_of="2025-02-11", **kwargs
    )


@pytest.mark.parametrize(
    "method", ["mad", "quantile", "lof", "isolation_forest"]
)
def test_frozen_release_cutoffs(method):
    """Equal-time and delayed reports cannot influence training or scoring."""
    rows = _rows()
    rows.loc[[39, 40], "available_at"] = rows.loc[[41, 42], "ds"].to_numpy()
    original = _fit(rows, method=method)
    revised = rows.copy()
    revised.loc[39:40, "actual"] = -1e8
    changed = _fit(revised.sample(frac=1, random_state=1), method=method)
    scored = original.score(rows)
    assert list(scored["n_history"]) == [39, 39]
    assert list(scored["residual"]) == [200, 0]
    pd.testing.assert_frame_equal(changed.score(rows), scored)
    first = original.score(rows, as_of="2025-02-12")
    pd.testing.assert_frame_equal(first, scored.iloc[:1])
    assert original.score(rows.iloc[:41]).empty
    assert scored.loc[0, "anomaly_score"] > scored.loc[1, "anomaly_score"]
    assert not scored.loc[1, "is_anomaly"]


def test_mad_and_quantile():
    """A median of zero and MAD of ten give a known normal threshold."""
    rows = _rows()
    scored = _fit(rows).score(rows)
    np.testing.assert_allclose(scored["anomaly_score"], [20, 0])
    np.testing.assert_allclose(scored["threshold"], 1.959963985 / 0.67448975)
    assert scored["is_anomaly"].tolist() == [True, False]
    rows.loc[42, "actual"] = -19.0
    scored = _fit(rows, method="quantile").score(rows)
    np.testing.assert_allclose(scored["threshold"], 19.0)
    assert scored["is_anomaly"].tolist() == [True, False]


@pytest.mark.parametrize("method", ["isolation_forest", "lof"])
def test_reference_estimators(method):
    """Reproduces separately fitted scikit-learn novelty scores."""
    rows = _rows()
    history = np.arange(-20, 21).reshape(-1, 1) / 20.0
    targets = np.array([[10.0], [0.0]])
    if method == "lof":
        reference = neighbors.LocalOutlierFactor(
            novelty=True, contamination=0.05, algorithm="kd_tree"
        )
    else:
        reference = ensemble.IsolationForest(contamination=0.05, random_state=0)
    reference.fit(history)
    scored = _fit(rows, method=method).score(rows)
    np.testing.assert_allclose(scored["threshold"], -reference.offset_)
    np.testing.assert_allclose(
        scored["anomaly_score"], -reference.score_samples(targets)
    )


def test_group_isolation():
    """Unseen groups and short histories retain missing flags."""
    rows = _rows()
    others = rows.iloc[-3:].assign(unique_id="y")
    unseen = rows.iloc[-2:].assign(unique_id="z")
    second = rows.iloc[:39].assign(
        horizon=2, origin=rows["origin"] - np.timedelta64(1, "D")
    )
    later = rows.iloc[-1:].assign(
        horizon=2, origin=rows["origin"] - np.timedelta64(1, "D")
    )
    frame = pd.concat([rows, others, unseen, second, later])
    scored = _fit(frame).score(frame)
    assert list(scored["n_history"]) == [41, 41, 1, 1, 0, 0, 39]
    assert list(scored["is_anomaly"].isna()) == [
        False,
        False,
        True,
        True,
        True,
        True,
        False,
    ]


@pytest.mark.parametrize("method", ["mad", "isolation_forest", "lof"])
def test_constant_history(method):
    """No spread leaves scale or density estimates inconclusive."""
    rows = _rows()
    rows.loc[:40, "actual"] = 1.0
    scored = _fit(rows, method=method).score(rows)
    assert (
        scored[["is_anomaly", "threshold", "anomaly_score"]].isna().all().all()
    )
    assert _fit(rows, method="quantile").score(rows)["is_anomaly"].all()


@pytest.mark.parametrize(
    "kw",
    [
        {"min_history": 1},
        {"min_history": True},
        {"method": "forest"},
        {"contamination": 0.0},
        {"contamination": True},
        {"contamination": 0.6},
        {"contamination": np.nan},
    ],
)
def test_invalid_options(kw):
    """Rejects invalid training settings."""
    with pytest.raises(ValueError):
        _fit(_rows(), **kw)


def test_invalid_rows():
    """Invalid timestamps, overflow and collisions are reported."""
    rows = _rows()
    fitted = _fit(rows)
    with pytest.raises(ValueError, match="later"):
        fitted.score(rows, as_of=fitted.as_of)
    with pytest.raises(ValueError, match="No residuals"):
        _fit(rows.iloc[-1:])
    with pytest.raises(ValueError, match="already exist"):
        fitted.score(rows.assign(threshold=0))
    with pytest.raises(ValueError, match="Residual"):
        fitted.score(rows.assign(actual=1e308, prediction=-1e308))
    with pytest.raises(ValueError, match="neighbor"):
        _fit(rows, method="lof").score(rows.assign(actual=1e300))


def test_labeled_metrics():
    """Unlabeled and unscored outcomes stay outside the confusion matrix."""
    rows = _rows().iloc[-7:].copy()
    rows["is_anomaly"] = pd.array([1, 1, 0, 0, 0, None, 1], dtype="boolean")
    rows["actual_anomaly"] = pd.array([1, 0, 1, 1, 0, 1, None], dtype="boolean")
    result = anomaly.anomaly_scores(rows, by=("horizon",)).iloc[0]
    assert result["horizon"] == 1
    assert (result["n"], result["n_labeled"], result["n_scored"]) == (7, 6, 5)
    assert (result["tp"], result["fp"], result["tn"], result["fn"]) == (
        1,
        1,
        1,
        2,
    )
    assert result["precision"] == result["false_positive_rate"] == 0.5
    assert result["recall"] == 1 / 3
    assert result["f1"] == 0.4
    unscored = anomaly.anomaly_scores(rows.iloc[-2:])
    assert unscored.loc[0, "n_scored"] == 0
    assert (
        unscored[["precision", "recall", "false_positive_rate", "f1"]]
        .isna()
        .all()
        .all()
    )
    with pytest.raises(ValueError, match="boolean"):
        anomaly.anomaly_scores(rows.assign(actual_anomaly="False"))
    with pytest.raises(ValueError, match="unique"):
        anomaly.anomaly_scores(rows, by=("horizon", "horizon"))
