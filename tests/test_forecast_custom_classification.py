# SPDX-License-Identifier: SUL-1.0
"""Reusable scikit-learn classifiers for nominal forecast trajectories."""

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble
from sklearn import neighbors
from sklearn import svm
from sklearn import tree

from falak_ml import forecast

_CLASSES = (91, -15, 730)
_COLUMNS = [f"prob_{value}" for value in _CLASSES]


def _history(size=90):
    """Returns a three-state series with adjacent positive dependence."""
    dates = pd.date_range("2024", periods=size)
    rng = np.random.default_rng(5)
    labels = np.repeat(rng.choice(_CLASSES, size=size // 3), 3)
    return pd.DataFrame({"ds": dates, "y": labels})


def _forest():
    return ensemble.RandomForestClassifier(
        n_estimators=15, random_state=81, n_jobs=1, max_depth=5
    )


def test_conditional_forest_matches_enumerated_joint():
    """Compare against independently trained conditional probability tables."""
    history = _history()
    options = dict(
        classes=_CLASSES,
        horizon=2,
        lags=(1,),
        calendar=False,
        estimator=_forest(),
    )
    model = forecast.fit_classification(history, **options)
    assert not hasattr(options["estimator"], "classes_")
    result = model.predict_proba()
    assert result.model.eq("RandomForestClassifier_chain").all()
    codes = np.array([_CLASSES.index(y) for y in history.y])
    states = np.eye(len(_CLASSES))
    inputs = np.column_stack((states[codes], np.zeros(len(codes))))
    start = _forest().fit(inputs[:-1], codes[1:])
    following = _forest().fit(
        np.column_stack((inputs[:-2], states[codes[1:-1]])), codes[2:]
    )
    first = start.predict_proba(inputs[-1:])[0]
    latest = np.tile(inputs[-1], (len(states), 1))
    transitions = following.predict_proba(np.column_stack((latest, states)))
    joint = first[:, None] * transitions
    np.testing.assert_allclose(result[_COLUMNS], [first, joint.sum(axis=0)])
    draws = model.sample_paths(num_samples=30000, seed=14)
    pd.testing.assert_frame_equal(
        draws, model.sample_paths(num_samples=30000, seed=14)
    )
    pairs = draws.pivot(index="sample", columns="horizon", values="prediction")
    empirical = pd.crosstab(pairs[1], pairs[2], normalize=True)
    np.testing.assert_allclose(
        empirical.reindex(index=_CLASSES, columns=_CLASSES, fill_value=0),
        joint,
        atol=0.012,
    )
    positions = np.unravel_index(joint.argmax(), joint.shape)
    future = model.make_future_dataframe().drop(columns="unique_id")
    future["y"] = np.take(_CLASSES, positions)
    scored = forecast.backtest_class_paths(
        pd.concat([history, future]), windows=1, **options
    )
    np.testing.assert_allclose(
        scored.conditional_log_loss.sum(), -np.log(joint[positions])
    )


def _panel():
    """Builds overlapping histories with different side information."""
    data = pd.concat(
        [_history().assign(unique_id=name) for name in ("a", "a/b")],
        ignore_index=True,
    )
    n = np.arange(len(data))
    data["available_at"] = data.ds + pd.to_timedelta(n // 90 + 1, "D")
    data["meter"] = np.cos(n)
    data["tariff"] = n % 5
    data["known_at"] = data.ds - pd.Timedelta(days=5)
    data["branch"] = np.where(n < 90, "large", "small")
    data["weight"] = n % 4
    return data.sample(frac=1, random_state=13)


def _options():
    return dict(
        classes=_CLASSES,
        horizon=3,
        past=("meter",),
        known=("tariff",),
        known_by_horizon={2: ()},
        sample_weight="weight",
        categorical=("branch",),
        max_history=60,
        estimator=_forest(),
    )


def test_direct_matches_fresh_folds_with_mixed_inputs():
    """Feature order, weights and class alignment agree with direct CV."""
    data = _panel()
    opts = _options()
    result = forecast.backtest_class_paths(
        data, windows=3, step=1, chain=False, **opts
    )
    direct = {key: value for key, value in opts.items() if key != "estimator"}
    expected = forecast.backtest_classification(
        data,
        models={"direct": _forest()},
        windows=3,
        step=1,
        **direct,
    )
    keys = ["origin", "unique_id", "ds"]
    pd.testing.assert_frame_equal(
        result.set_index(keys)[_COLUMNS].sort_index(),
        expected.set_index(keys)[_COLUMNS].sort_index(),
    )
    assert result.bridge.eq(2).all()
    assert np.isfinite(forecast.classification_scores(result).log_loss).all()


def test_scenarios_and_publication_cutoff():
    """Only scoring, never forecasting, may depend on the held-out sequence."""
    history = _panel()
    opts = _options()
    result = forecast.backtest_class_paths(history, windows=1, **opts)
    origin = result.origin.iloc[0]
    alt = history.copy()
    alt.loc[history.available_at >= origin, ["y", "meter"]] = [_CLASSES[0], -98]
    changed = forecast.backtest_class_paths(alt, windows=1, **opts)
    pd.testing.assert_frame_equal(result[_COLUMNS], changed[_COLUMNS])
    model = forecast.fit_classification(history[history.ds < origin], **opts)
    future = model.make_future_dataframe().merge(history.drop(columns="y"))
    pd.testing.assert_frame_equal(
        model.predict_proba(future=future)[_COLUMNS], result[_COLUMNS]
    )
    with pytest.raises(ValueError, match="known_at|available|released"):
        model.predict_proba(future=future.assign(known_at=origin))


def test_single_class_and_unseen_labels(tmp_path):
    """Do not fit a learner on one label or serialize arbitrary estimators."""
    history = _history()
    history["y"] = _CLASSES[1]
    model = forecast.fit_classification(
        history, classes=_CLASSES, horizon=2, estimator=_forest()
    )
    np.testing.assert_array_equal(
        model.predict_proba()[_COLUMNS], [[0, 1, 0], [0, 1, 0]]
    )
    path = tmp_path / "existing.json"
    path.write_text("unchanged", encoding="utf-8")
    with pytest.raises(ValueError, match="custom classifier"):
        model.save(path, data_only=True)
    assert path.read_text(encoding="utf-8") == "unchanged"


class _Invalid(tree.DecisionTreeClassifier):
    """Mimics a classifier that returns logits instead of probabilities."""

    def predict_proba(self, X, check_input=True):
        return super().predict_proba(X, check_input) + 1


def test_invalid_estimator_configuration():
    """Fail early for unsupported options and malformed live probabilities."""
    history = _history().assign(weight=1)
    opts = dict(classes=_CLASSES, horizon=3)
    with pytest.raises(ValueError, match="inverse_penalty"):
        forecast.fit_classification(
            history, estimator=_forest(), inverse_penalty=0.1, **opts
        )
    with pytest.raises(ValueError, match="sample_weight"):
        forecast.fit_classification(
            history,
            estimator=neighbors.KNeighborsClassifier(),
            sample_weight="weight",
            **opts,
        )
    with pytest.raises(ValueError, match="predict_proba"):
        forecast.fit_classification(history, estimator=svm.LinearSVC(), **opts)
    model = forecast.fit_classification(history, estimator=_Invalid(), **opts)
    with pytest.raises(ValueError, match="probab"):
        model.predict_proba()
