# SPDX-License-Identifier: SUL-1.0
"""Cross-target classification and release checks with mixed label types."""

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble
from sklearn import tree
from sklearn.utils import validation

from falak_ml import forecast

_CLASSES = {"mode": ("ON", "OFF"), "phase": (3, -9, 71)}
_OPTIONS = dict(classes=_CLASSES, horizon=2, lags=(1,), calendar=False)


def _panel(size=120):
    switches = np.random.default_rng(100).choice(["ON", "OFF"], size)
    return pd.DataFrame(
        {
            "ds": pd.date_range("2021", periods=size),
            "mode": switches,
            "phase": np.where(np.roll(switches, 1) == "ON", 3, -9),
        }
    )


def test_cross_lags_and_probability_alignment(tmp_path):
    """A random switch on one machine determines the other a period later."""
    data = _panel()
    fit = forecast.fit_multivariate_classification(data, **_OPTIONS)
    assert isinstance(fit, forecast.FittedMultivariateClassification)
    assert fit.classes == _CLASSES
    assert fit.origin == data.ds.iat[-1] + pd.Timedelta(1, "D")
    assert fit.horizon == 2
    assert fit.validation_report().empty
    prediction = fit.predict_proba()
    for key, labels in _CLASSES.items():
        columns = [f"prob_{label}" for label in labels]
        np.testing.assert_allclose(prediction[key][columns].sum(axis=1), 1)
        path = tmp_path / f"{key}.json"
        fit.models[key].save(path)
        restored = forecast.load_classification(path)
        pd.testing.assert_frame_equal(prediction[key], restored.predict_proba())
    assert prediction["phase"].prob_71.eq(0).all()
    assert prediction["phase"].prediction.iat[0] == (
        3 if data["mode"].iat[-1] == "ON" else -9
    )

    results = forecast.backtest_multivariate_classification(
        data, windows=5, step=1, **_OPTIONS
    )
    phase = results["phase"]
    first = phase.loc[phase.horizon == 1]
    assert first.actual.eq(first.prediction).all()
    assert (first[["prob_3", "prob_-9"]].max(axis=1) > 0.9).all()
    for rows in results.values():
        assert forecast.classification_scores(rows).n.item() == 10


@pytest.mark.parametrize("chain", [True, False])
def test_matches_explicit_lags(chain):
    """Rebuild the complete design manually for the integer component."""
    data = _panel()
    data["_class_lag_0_0"] = np.sin(np.arange(len(data)))
    options = dict(
        horizon=2,
        chain=chain,
        calendar=False,
        past_lags={"_class_lag_0_0": (3,)},
    )
    fit = forecast.fit_multivariate_classification(
        data.sample(frac=1, random_state=1),
        classes=_CLASSES,
        lags={"mode": (1, 3), "phase": (2,)},
        past=("_class_lag_0_0",),
        **options,
    )
    manual = data.assign(
        y=data.phase,
        on=data["mode"].eq("ON").astype(float),
        off=data["mode"].eq("OFF").astype(float),
    )
    options["past_lags"].update(on=(1, 3), off=(1, 3))
    model = forecast.fit_classification(
        manual,
        classes=_CLASSES["phase"],
        lags=(2,),
        past=("_class_lag_0_0", "on", "off"),
        **options,
    )
    pd.testing.assert_frame_equal(
        fit.predict_proba()["phase"], model.predict_proba()
    )


@pytest.mark.parametrize("shared", [0, 3])
def test_exclusive_release_with_multiple_series(shared):
    """Late rows cannot train any classifier or provide cross-target lags."""
    data = _panel()
    data = pd.concat(
        [
            data.assign(unique_id="A", plant="north"),
            data.assign(unique_id="B", plant="south"),
        ]
    )
    data["a_time"] = data.ds + pd.Timedelta(1, "D")
    data["b_time"] = data.ds + pd.Timedelta(2, "D")
    data["available_at"] = data.ds + pd.Timedelta(shared, "D")
    data["price"] = np.sin(np.arange(len(data)))
    data["known_at"] = data.ds - pd.Timedelta(7, "D")
    data["weight"] = np.arange(len(data)) % 2 + 1
    options = dict(
        releases={"mode": "a_time", "phase": "b_time"},
        known=("price",),
        sample_weight="weight",
        categorical=("plant",),
        **_OPTIONS,
    )
    original = forecast.backtest_multivariate_classification(
        data, windows=1, **options
    )
    origin = original["mode"].origin.iat[0]
    late = data[["b_time", "available_at"]].max(axis=1) >= origin
    data.loc[late, ["mode", "phase"]] = ["OFF", 71]
    data.loc[late, "weight"] = 10_000
    repeated = forecast.backtest_multivariate_classification(
        data, windows=1, **options
    )
    fit = forecast.fit_multivariate_classification(
        data[data.ds < origin], **options
    )
    assert fit.origin == origin
    future = fit.make_future_dataframe().merge(
        data[["unique_id", "ds", "price", "known_at"]], on=["unique_id", "ds"]
    )
    live = fit.predict_proba(future=future)
    for key, labels in _CLASSES.items():
        columns = [f"prob_{label}" for label in labels]
        assert original[key].bridge.eq(max(2, shared)).all()
        np.testing.assert_array_equal(
            original[key][columns], repeated[key][columns]
        )
        np.testing.assert_array_equal(
            original[key][columns], live[key][columns]
        )
    future["known_at"] = origin
    with pytest.raises(ValueError, match="known_at"):
        fit.sample_paths(future=future)


def test_rng_streams_and_constant_target():
    """Each target has a reproducible stream independent of key order."""
    data = _panel()
    data["same"] = data["mode"]
    data["phase"] = 71
    labels = dict(_CLASSES, same=_CLASSES["mode"])
    kwargs = dict(horizon=3, lags=(1,), calendar=False)
    fit = forecast.fit_multivariate_classification(
        data, classes=labels, **kwargs
    )
    other = forecast.fit_multivariate_classification(
        data, classes=dict(reversed(list(labels.items()))), **kwargs
    )
    draws = fit.sample_paths(seed=7, num_samples=80)
    repeated = other.sample_paths(seed=7, num_samples=80)
    for key in labels:
        pd.testing.assert_frame_equal(draws[key], repeated[key])
    assert not draws["mode"].prediction.equals(draws["same"].prediction)
    assert draws["phase"].prediction.eq(71).all()
    for seed in [-1, False, 1.0, np.timedelta64(2, "s")]:
        with pytest.raises(ValueError, match="seed"):
            fit.sample_paths(seed=seed)


def test_different_estimators_and_validation():
    """Only the component with a validation recipe returns fold audits."""
    data = _panel()
    model = ensemble.HistGradientBoostingClassifier(
        max_iter=8, min_samples_leaf=3, random_state=1
    )
    if not validation.has_fit_parameter(model, "X_val"):
        pytest.skip("Explicit validation needs scikit-learn 1.7")
    estimators = {
        "phase": tree.DecisionTreeClassifier(random_state=3),
        "mode": forecast.validated_classifier(model, validation=20),
    }
    fit = forecast.fit_multivariate_classification(
        data, estimator=estimators, **_OPTIONS
    )
    report = fit.validation_report()
    assert report.component.tolist() == ["mode", "mode"]
    assert report.validation_rows.tolist() == [20, 20]
    assert (report.last_release < report.validation_start).all()
    assert fit.predict_proba()["phase"].prob_71.eq(0).all()


@pytest.mark.parametrize(
    "options, message",
    [
        ({"classes": {"phase": (3, -9)}}, "two target"),
        ({"classes": {"ds": ("A", "B"), **_CLASSES}}, "target"),
        ({"lags": {"phase": (1,)}}, "every target"),
        ({"estimator": {"phase": None}}, "every target"),
        ({"known": ("phase",)}, "feature columns"),
        ({"past": ("_class_lag_0_0",)}, "feature columns"),
        ({"sample_weight": "mode"}, "feature columns"),
        ({"releases": {"mode": "phase", "phase": "phase"}}, "releases"),
        ({"releases": {"phase": "b_time"}}, "releases"),
        ({"past_lags": {"mode": (1,)}}, "past"),
    ],
)
def test_collisions(options, message):
    with pytest.raises(ValueError, match=message):
        forecast.fit_multivariate_classification(
            _panel(), **(_OPTIONS | options)
        )


def test_late_missing_and_unknown():
    data = _panel()
    data["release"] = data.ds - pd.Timedelta(1, "D")
    clocks = dict.fromkeys(_CLASSES, "release")
    with pytest.raises(ValueError, match="precede"):
        forecast.fit_multivariate_classification(
            data, releases=clocks, **_OPTIONS
        )
    data.loc[1, "release"] = pd.NaT
    with pytest.raises(ValueError, match="complete"):
        forecast.fit_multivariate_classification(
            data, releases=clocks, **_OPTIONS
        )
    data.loc[0, "mode"] = None
    with pytest.raises(ValueError, match="observed rows"):
        forecast.fit_multivariate_classification(data, **_OPTIONS)
    data.loc[0, "mode"] = "unknown"
    with pytest.raises(ValueError, match="missing from classes"):
        forecast.fit_multivariate_classification(data, **_OPTIONS)
