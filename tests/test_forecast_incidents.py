# SPDX-License-Identifier: SUL-1.0
"""Independent checks for multivariate detection and incident aggregation."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base
from sklearn import tree

from falak_ml.forecast.detection import Detector, detect, detection_scores
from falak_ml.forecast.incidents import (
    fit_event_aggregator,
    fit_joint_detector,
)

_DATES = pd.date_range("2025-03-01", periods=60)
_CUTOFF = _DATES[52]


def _signals():
    """Two correlated components with an unusual final pair."""
    level = np.arange(len(_DATES)) % 4
    rows = pd.DataFrame(
        {
            "unique_id": np.repeat(["east", "west"], len(level)),
            "ds": _DATES.append(_DATES),
            "available_at": _DATES.append(_DATES),
            "level": np.tile(level, 2).astype(float),
        }
    )
    rows.loc[len(rows) - 1, "level"] = 0
    return rows


def _labels():
    return pd.DataFrame(
        {
            "ds": _DATES,
            "available_at": _DATES,
            "is_anomaly": np.arange(len(_DATES)) % 4 >= 2,
        }
    )


def _fit(data, **kwargs):
    opts = dict(as_of=_CUTOFF, calibration=20, columns=["level"])
    opts.update(kwargs)
    return fit_joint_detector(data, **opts)


def _aggregate(data, labels, **kwargs):
    return fit_event_aggregator(
        data, labels, as_of=_CUTOFF, columns=["level"], **kwargs
    )


def test_joint_distance_against_direct_solve():
    """The final pair is unusual even though each value occurs regularly."""
    rows = _signals()
    model = _fit(rows.sample(frac=1, random_state=3))
    values = rows.pivot(index="ds", columns="unique_id", values="level").values
    train = values[:32]
    standardized = (values - train.mean(axis=0)) / train.std(axis=0)
    covariance = np.cov(standardized[:32].T, ddof=0) + 0.01 * np.eye(2)
    distances = np.array(
        [
            np.sqrt(item @ np.linalg.solve(covariance, item))
            for item in standardized
        ]
    )
    result = model.score(rows)
    assert (model.n_history, model.n_calibration) == (32, 20)
    np.testing.assert_allclose(result["anomaly_score"], distances[52:])
    assert result["is_anomaly"].tolist() == [False] * 7 + [True]
    assert result["p_value"].iloc[-1] == 1 / 21
    assert result["unique_id"].unique().tolist() == ["joint"]


def test_centroid_distance_ranks_and_inclusive_threshold():
    rows = _signals()
    rows["level"] = rows["level"].ge(2).astype(float)
    model = _fit(rows, method="kmeans", alpha=1 / 21)
    result = model.score(rows)
    np.testing.assert_allclose(result["anomaly_score"], [0] * 7 + [2])
    np.testing.assert_allclose(result["p_value"], [1] * 7 + [1 / 21])
    assert result["is_anomaly"].iloc[-1]
    flat = rows.assign(level=0)
    assert _fit(flat).score(flat)["p_value"].eq(1).all()


def test_delayed_training_and_overlapping_windows_are_purged():
    """Calibration starts with days 30..32, leaving training endpoints 2..29."""
    data = _signals()
    data.loc[10, "available_at"] = _DATES[30]
    model = _fit(data, window=3)
    assert model.n_history == 25  # Endpoints 10, 11 and 12 must be purged.
    changed = data.copy()
    changed.loc[10, "level"] = 1000.0
    changed.loc[changed["ds"] >= _CUTOFF, "level"] = np.inf
    other = _fit(changed, window=3)
    pd.testing.assert_frame_equal(model.score(data), other.score(data))


def test_late_signals_break_windows_without_skipping_a_day():
    rows = _signals()
    model = _fit(rows, window=2)
    delayed = rows["ds"].eq(_DATES[53])
    rows.loc[delayed, "available_at"] = _DATES[57]
    part = model.score(rows, as_of=_DATES[57])
    assert part["is_anomaly"].isna().tolist() == [
        False,
        True,
        True,
        False,
        False,
    ]
    assert part["p_value"].isna().equals(part["available_at"].isna())
    full = model.score(rows, as_of=_DATES[58])
    assert full["is_anomaly"].notna().all()
    assert full["available_at"].iloc[1:3].eq(_DATES[57]).all()
    assert model.score(rows.tail(1))["is_anomaly"].isna().all()
    assert model.score(rows[rows["ds"] < _CUTOFF]).empty
    assert model.score(rows[rows["ds"] > _CUTOFF], as_of=_DATES[53]).empty


def test_two_leads_and_model_selection_use_signed_errors():
    rows = _signals()
    one = rows.assign(
        model="baseline",
        prediction=7.0,
        actual=7 + rows["level"],
        origin=rows["ds"],
        horizon=1,
    )
    two = one.assign(origin=rows["ds"] - pd.Timedelta(days=1), horizon=2)
    data = pd.concat(
        [one.assign(prediction=-90), two, two.assign(model="other")]
    )
    fit = _fit(data, columns=(), model="baseline", horizon=2)
    assert fit.n_history == 31
    actual = fit.score(data)
    assert actual["ds"].tolist() == list(_DATES[53:])
    assert actual["is_anomaly"].tolist() == [False] * 6 + [True]
    assert actual["horizon"].eq(2).all()


def test_logistic_aggregation_of_two_detector_votes():
    rows = _signals()
    checks = detect(
        rows,
        {
            "low": Detector("fixed", 1.0, column="level"),
            "high": Detector("fixed", 2.0, column="level"),
        },
    )
    labels = _labels().assign(unique_id="event")
    checks.loc[2, "flag_high"] = pd.NA
    model = fit_event_aggregator(
        checks, labels, as_of=_CUTOFF, columns=["flag_low", "flag_high"]
    )
    assert model.n_history == 51
    result = model.predict(checks)
    assert result["event_probability"].between(0, 1).all()
    assert (
        result["is_anomaly"].tolist()[:-1]
        == labels["is_anomaly"].tolist()[52:-1]
    )
    metrics = detection_scores(result, labels)
    assert metrics["n"].iloc[0] == 8
    assert metrics["tp"].iloc[0] >= 3
    absent = checks[checks["unique_id"] == "east"]
    assert model.predict(absent)["is_anomaly"].isna().all()


def test_tree_learns_exclusive_or_and_clones_estimator():
    rows = _signals()
    rows.loc[rows["unique_id"] == "east", "level"] %= 2
    rows.loc[rows["unique_id"] == "west", "level"] //= 2
    labels = _labels().assign(
        is_anomaly=np.tile([False, True, True, False], 15)
    )
    estimator = tree.DecisionTreeClassifier(random_state=0)
    model = _aggregate(rows, labels, classifier=estimator)
    assert not hasattr(estimator, "tree_")
    observed = model.predict(rows.sample(frac=1, random_state=7))
    assert observed["event_probability"].tolist() == [0, 1, 1, 0, 0, 1, 1, 1]


def test_event_alignment_and_cutoff_exclude_late_labels_and_signals():
    rows = _signals()
    labels = _labels()
    labels.loc[44, "available_at"] = _CUTOFF
    rows.loc[45, "available_at"] = _CUTOFF
    fit = _aggregate(rows, labels, window=2)
    assert fit.n_history == 48
    changed = labels.copy()
    changed.loc[changed["available_at"] >= _CUTOFF, "is_anomaly"] = False
    altered = rows.copy()
    altered.loc[altered["available_at"] >= _CUTOFF, "level"] = 999
    second = _aggregate(altered, changed.iloc[::-1], window=2)
    pd.testing.assert_frame_equal(fit.predict(rows), second.predict(rows))
    as_of = _DATES[55]
    rows.loc[53, "available_at"] = as_of
    result = fit.predict(rows, as_of=as_of)
    assert result["is_anomaly"].isna().tolist() == [False, True, True]
    assert (
        result["event_probability"].isna().equals(result["available_at"].isna())
    )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"columns": []}, "distinct signal"),
        ({"columns": "level"}, "distinct signal"),
        ({"columns": ["level", "level"]}, "distinct signal"),
        ({"columns": ["noise"]}, "Missing signal"),
        ({"horizon": 3}, "No released"),
        ({"method": None}, "mahalanobis"),
        ({"method": "max"}, "mahalanobis"),
        ({"method": "kmeans", "clusters": 5}, "distinct training"),
        ({"clusters": 3}, "only to kmeans"),
        ({"calibration": 18}, "Increase calibration"),
        ({"calibration": 52}, "Insufficient"),
        ({"calibration": 51}, "at least two"),
        ({"alpha": 1.0}, "strictly between"),
        ({"window": 0}, "window"),
    ],
)
def test_joint_validation(options, message):
    with pytest.raises(ValueError, match=message):
        _fit(_signals(), **options)


def test_unrecognized_series_bad_origin_and_extreme_values():
    rows = _signals()
    model = _fit(rows)
    with pytest.raises(ValueError, match="later than fit"):
        model.score(rows, as_of=_CUTOFF)
    with pytest.raises(ValueError, match="Unexpected series"):
        model.score(rows.assign(unique_id=rows["unique_id"] + "x"))
    rows.loc[53, "level"] = 1e230
    with pytest.raises(ValueError, match="too large"):
        model.score(rows)
    rows["origin"] = rows["ds"]
    rows.loc[53, "origin"] -= pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="shared origin"):
        model.score(rows)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda x: x.drop(columns="is_anomaly"), "one is_anomaly"),
        (lambda x: pd.concat([x, x]), "one is_anomaly"),
        (lambda x: x.assign(unique_id=np.arange(len(x))), "single event"),
        (
            lambda x: x.assign(ds=x["ds"].dt.tz_localize("UTC")),
            "timezone-naive",
        ),
        (
            lambda x: x.assign(available_at=x["ds"] - pd.Timedelta(1, "h")),
            "precedes",
        ),
        (lambda x: x.assign(is_anomaly=False), "both event classes"),
        (lambda x: x.assign(is_anomaly=1), "boolean anomaly"),
    ],
)
def test_event_validation(change, message):
    with pytest.raises(ValueError, match=message):
        _aggregate(_signals(), change(_labels()))


class _Invalid(base.ClassifierMixin, base.BaseEstimator):
    """Malformed classifier with selectable class order."""

    def __init__(self, reverse=False):
        self.reverse = reverse
        self.classes_ = None

    def fit(self, x, y):
        """Checks input alignment before returning a malformed model."""
        assert len(x) == len(y)
        self.classes_ = [1, 0] if self.reverse else [0, 1]
        return self

    def predict_proba(self, x):
        """Returns two classes with probabilities summing to two."""
        return np.ones((len(x), 2))


def test_classifier_contract():
    rows = _signals()
    labels = _labels()
    with pytest.raises(ValueError, match="binary classifier"):
        _aggregate(rows, labels, classifier=tree.DecisionTreeRegressor())
    with pytest.raises(ValueError, match="classifier classes"):
        _aggregate(rows, labels, classifier=_Invalid(True))
    fit = _aggregate(rows, labels, classifier=_Invalid())
    with pytest.raises(ValueError, match="class probabilities"):
        fit.predict(rows)


def test_wide_correlated_panel_retains_orthogonal_deviations():
    """Compare a thin decomposition against a full covariance solve."""
    rows = _signals()
    generator = np.random.default_rng(7)
    columns = [f"s{index}" for index in range(24)]
    rows[columns] = generator.normal(size=(len(rows), len(columns)))
    model = _fit(rows, columns=columns, window=2)
    panel = np.hstack(
        [group[columns].to_numpy() for _, group in rows.groupby("unique_id")]
    )
    vectors = np.hstack([panel[:-1], panel[1:]])
    train = vectors[:30]
    assert model.n_history == len(train)
    scaled = (vectors - train.mean(axis=0)) / train.std(axis=0)
    covariance = np.cov(scaled[:30].T, ddof=0) + 0.01 * np.eye(96)
    expected = np.sqrt(
        np.sum(
            scaled[-8:].T * np.linalg.solve(covariance, scaled[-8:].T), axis=0
        )
    )
    np.testing.assert_allclose(model.score(rows)["anomaly_score"], expected)


def test_unreleased_text_cannot_change_numeric_signal_type():
    rows = _signals()
    corrupted = rows.astype({"level": object})
    corrupted.loc[corrupted["ds"] >= _CUTOFF, "level"] = "pending"
    model = _fit(corrupted)
    pd.testing.assert_frame_equal(model.score(rows), _fit(rows).score(rows))
    with pytest.raises(ValueError, match="numeric level"):
        model.score(corrupted)
    corrupted.loc[0, "level"] = 2**53 + 1
    with pytest.raises(ValueError, match="precision loss"):
        _fit(corrupted)
