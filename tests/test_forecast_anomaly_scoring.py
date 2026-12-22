# SPDX-License-Identifier: SUL-1.0
"""Check distributional surprise and threshold metrics against known answers."""

import math

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import anomaly_scoring as scoring


def _samples(draws=(1, 3), actual=3):
    day = pd.Timestamp("2026-01-01")
    return pd.DataFrame(
        dict(
            ds=day,
            origin=day,
            available_at=day + pd.Timedelta(2, "h"),
            model="samples",
            unique_id="item",
            horizon=1,
            sample=np.arange(len(draws)),
            prediction=draws,
            actual=actual,
        )
    )


@pytest.mark.parametrize(
    "family, expected",
    [
        ("gaussian", math.log(2 * math.pi) / 2 + 0.5),
        ("laplace", math.log(2) + 1),
        ("cauchy", math.log(math.pi * 0.5 * 5)),
        ("exponential", math.log(2) + 1.5),
        ("poisson", 2 - 3 * math.log(2) + math.log(6)),
        ("gamma", math.log(6) - 3 * math.log(3) + 6 - 4 * math.log(2)),
    ],
)
def test_sample_nll(family, expected):
    samples = _samples()
    released = samples.available_at.iloc[0]
    assert scoring.sample_nll(samples, family=family, as_of=released).empty
    output = scoring.sample_nll(samples.iloc[::-1], family=family)
    assert output.anomaly_score.tolist() == pytest.approx([expected])
    assert output.prediction.tolist() == [2.0]
    assert output.actual.tolist() == [3]
    assert output.family.tolist() == [family]


def test_score_sample_per_model():
    inputs = pd.concat(
        [_samples(), _samples((2, 3, 4)).assign(model="another")]
    )
    output = scoring.sample_nll(inputs, family="laplace")
    assert output.model.tolist() == ["samples", "another"]
    assert output.anomaly_score.tolist() == pytest.approx(
        [math.log(2) + 1, math.log(4 / 3)]
    )
    with pytest.raises(ValueError, match="Conflicting actual"):
        scoring.sample_nll(inputs.assign(actual=[3, 3, 1, 1, 1]))
    changed = inputs.copy()
    changed.loc[changed.model == "another", "available_at"] += pd.Timedelta(
        1, "h"
    )
    with pytest.raises(ValueError, match="Conflicting release"):
        scoring.sample_nll(changed)


@pytest.mark.parametrize(
    "family, samples, reason",
    [
        ("normal", _samples(), "Unknown"),
        ("poisson", _samples((1.0, 2.5)), "integer"),
        ("poisson", _samples((0, 0)), "finite likelihood"),
        ("exponential", _samples(actual=-1), "nonnegative"),
        ("gamma", _samples((0, 1)), "strictly positive"),
        ("gaussian", _samples((4, 4)), "positive"),
        ("gaussian", _samples((4,)), "at least two"),
        ("gaussian", _samples((1e308, 1e308)), "numeric range"),
        (
            "gaussian",
            _samples().drop(columns="sample").assign(quantile=[0.1, 0.7]),
            "sample forecasts",
        ),
        ("cauchy", _samples().assign(actual=[1, 2]), "Inconsistent"),
    ],
)
def test_impossible_outcomes(family, samples, reason):
    with pytest.raises(ValueError, match=reason):
        scoring.sample_nll(samples, family=family)


def test_unreleased_outcome_does_not_affect_likelihood():
    inputs = pd.concat(
        [
            _samples(),
            _samples(actual=-1).assign(
                unique_id="late", available_at=pd.Timestamp("2026-01-02")
            ),
        ]
    )
    output = scoring.sample_nll(inputs, family="poisson", as_of="2026-01-02")
    assert output.unique_id.tolist() == ["item"]


def _checks():
    dates = pd.date_range("2025", periods=6)
    frame = pd.DataFrame(dict(unique_id="joint", ds=dates))
    return frame.assign(distance=[5, 4, 3, 2, np.nan, 10]), frame.assign(
        is_anomaly=[True, False, True, False, True, None]
    )


def test_score_curves():
    checks, labels = _checks()
    report = scoring.anomaly_curves(checks, labels.iloc[::-1], score="distance")
    assert (report.n_labeled, report.n_scored, report.coverage) == (5, 4, 0.8)
    assert report.roc_auc == pytest.approx(3 / 4)
    assert report.average_precision == pytest.approx((1 + 2 / 3) / 2)
    np.testing.assert_allclose(report.roc.tpr, [0, 0.5, 0.5, 1, 1])
    np.testing.assert_allclose(report.roc.fpr, [0, 0, 0.5, 0.5, 1])
    table = report.precision_recall.set_index("threshold")
    assert table.loc[3].precision == pytest.approx(2 / 3)
    assert table.loc[3].recall == 1
    assert np.isnan(table.index[-1])


def test_curve_validation():
    checks, labels = _checks()
    with pytest.raises(ValueError, match="score column"):
        scoring.anomaly_curves(checks, labels)
    checks = checks.rename(columns={"distance": "anomaly_score"})
    with pytest.raises(ValueError, match="both positive and negative"):
        scoring.anomaly_curves(checks, labels.assign(is_anomaly=False))
    with pytest.raises(ValueError, match="boolean"):
        scoring.anomaly_curves(checks, labels.assign(is_anomaly=1))
    with pytest.raises(ValueError, match="one row"):
        scoring.anomaly_curves(pd.concat([checks, checks]), labels)
    with pytest.raises(ValueError, match="finite"):
        scoring.anomaly_curves(checks.assign(anomaly_score=np.inf), labels)
