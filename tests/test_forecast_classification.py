# SPDX-License-Identifier: SUL-1.0
"""Checks pooled nominal forecasts, event-time cutoffs and class scoring."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base
from sklearn import dummy
from sklearn import metrics
from sklearn import tree

from falak_ml.forecast import classification as fc

_CLASSES = ("blue", "red", "green")
_PROB = [f"prob_{label}" for label in _CLASSES]


def _data():
    """Two phase-shifted cycles, both predictable from their latest state."""
    return pd.DataFrame(
        {
            "ds": list(pd.date_range("2023", periods=30)) * 2,
            "unique_id": ["b"] * 30 + ["a"] * 30,
            "y": list(_CLASSES) * 10 + ["red", "green", "blue"] * 10,
        }
    )


def _options():
    return dict(
        classes=_CLASSES,
        horizon=3,
        calendar=False,
        lags=(1,),
        models={"tree": tree.DecisionTreeClassifier(random_state=2)},
    )


def test_direct_multiclass():
    """All leads forecast their own class and stay aligned to series IDs."""
    frame = _data().sample(frac=1, random_state=1)
    before = frame.copy()
    params = _options()
    params["models"]["prior"] = dummy.DummyClassifier()
    result = fc.run_classification(frame, **params, windows=3, step=1)
    pd.testing.assert_frame_equal(frame, before)
    assert not hasattr(params["models"]["tree"], "classes_")
    past = fc.backtest_classification(frame, **params, windows=3, step=1)
    future = fc.predict_proba(frame, **params)
    pd.testing.assert_frame_equal(past, result.backtest)
    pd.testing.assert_frame_equal(future, result.future)
    assert len(past) == 36
    assert len(future) == 12
    assert list(result.leaderboard.model) == ["tree", "prior"]
    assert result.leaderboard.iloc[0].accuracy == 1
    perfect = future[future.model == "tree"]
    assert perfect.prediction.tolist() == ["red", "green", "blue", *_CLASSES]
    assert perfect.reference.tolist() == ["blue"] * 3 + ["green"] * 3
    assert "actual" not in future
    np.testing.assert_allclose(future[_PROB].sum(axis=1), 1)
    scores = fc.classification_scores(
        past, by=("unique_id", "origin", "horizon")
    )
    assert scores.n.tolist() == [1] * len(past)


def test_known_covariate_changes_prediction():
    """A known schedule alone can determine a future nominal outcome."""
    rng = np.random.default_rng(1)
    data = pd.DataFrame(
        {
            "ds": pd.date_range("2023", periods=123),
            "schedule": rng.integers(3, size=123),
            "known_at": pd.Timestamp("2022"),
        }
    )
    data["y"] = np.array(_CLASSES)[data.schedule]
    data.loc[120:, "y"] = None
    options = dict(**_options(), known=("schedule",))
    result = fc.run_classification(data, **options, windows=2)
    assert result.leaderboard.accuracy.iloc[0] == 1
    past = fc.backtest_classification(data.iloc[:-3], **options, windows=2)
    pd.testing.assert_frame_equal(past, result.backtest)
    for code, label in enumerate(_CLASSES):
        data.loc[120:, "schedule"] = code
        assert fc.predict_proba(data, **options).prediction.eq(label).all()
    with pytest.raises(ValueError, match="Missing known"):
        fc.predict_proba(data.iloc[:-3], **options)
    data.loc[120:, "known_at"] = data.ds[120]
    with pytest.raises(ValueError, match="strictly before"):
        fc.predict_proba(data, **options)
    data["known_at"] = data.ds
    data.loc[120:, "known_at"] = pd.Timestamp("2022")
    with pytest.raises(ValueError, match="No eligible"):
        fc.predict_proba(data, **options)


def test_default_classifier_leaves_room_for_surprises():
    """States drawn with fixed chances never get a chance of zero."""
    chances = np.array([0.6, 0.35, 0.05])
    rng = np.random.default_rng(4)
    size = 240
    data = pd.DataFrame(
        {
            "ds": np.tile(pd.date_range("2023", periods=size), 3),
            "unique_id": np.repeat(["a", "b", "c"], size),
            "y": rng.choice(_CLASSES, size=3 * size, p=chances),
        }
    )
    past = fc.backtest_classification(
        data, classes=_CLASSES, horizon=2, windows=20
    )
    assert past[_PROB].to_numpy().min() > 0
    truth = -np.log(chances[[_CLASSES.index(y) for y in past.actual]]).mean()
    score = fc.classification_scores(past).log_loss.item()
    assert score == pytest.approx(truth, rel=0.1)


def test_unpublished_labels():
    """Even one late series cuts off the whole panel at the first gap."""
    data = _data()
    data["available_at"] = data.ds
    data.loc[27, "available_at"] = pd.Timestamp("2023-01-31")
    future = fc.predict_proba(data, **_options())
    assert future.bridge.eq(3).all()
    assert future.n_train.eq(27).all()
    data.loc[data.ds >= data.ds[27], "y"] = "blue"
    pd.testing.assert_frame_equal(future, fc.predict_proba(data, **_options()))
    data["available_at"] = data.ds + np.timedelta64(1, "D")
    past = fc.backtest_classification(
        data, **_options(), windows=1, max_history=15
    )
    assert past.n_train.eq(15).all()
    assert past.bridge.eq(1).all()


def test_late_new_class_and_csv(tmp_path):
    """No appearance of a held-out class may alter the fit at that origin."""
    data = _data().iloc[:30].copy()
    data["y"] = [1.0] * 27 + [2.0, 3.0, 1.0]
    path = tmp_path / "panel.csv"
    data.to_csv(path, index=False)
    past = fc.backtest_classification(
        path, classes=(3, 1, 2), horizon=3, windows=1
    )
    assert past.actual.tolist() == [2, 3, 1]
    assert past.prediction.tolist() == [1] * 3
    assert past.prob_2.eq(0).all()
    assert past.prob_3.eq(0).all()
    assert np.isfinite(fc.classification_scores(past).log_loss.iloc[0])
    live = fc.predict_proba(data, classes=(3, 1, 2), horizon=3)
    assert live.model.eq("extra_trees").all()


def test_align_classifier_order():
    """Aligns classifier columns after remapping noncontiguous target codes."""

    class Reordered(base.ClassifierMixin, base.BaseEstimator):
        """Advertise reverse fitted classes with strict column order."""

        def fit(self, features, labels):
            """Record the observed classes."""
            assert len(features) == len(labels)
            self.classes_ = np.unique(labels)[::-1]
            return self

        def predict_proba(self, features):
            """Prefer the largest observed label."""
            return np.tile([1, 0], (len(features), 1))

    data = _data().iloc[:30].copy()
    data.loc[data.y.eq("red"), "y"] = "blue"
    out = fc.predict_proba(
        data, {"reordered": Reordered()}, classes=_CLASSES, horizon=2
    )
    assert out.prediction.eq("green").all()


def _predictions():
    return pd.DataFrame(
        {
            "model": "test",
            "prediction": ["a", "b", "b", "b"],
            "actual": ["a", "b", "a", "c"],
            "prob_a": [0.8, 0.2, 0.3, 0.1],
            "prob_b": [0.1, 0.6, 0.6, 0.8],
            "prob_c": [0.1, 0.2, 0.1, 0.1],
        }
    )


def test_metrics_match_reference():
    """Checks hard and soft scores independently of the training algorithm."""
    data = _predictions()
    result = fc.classification_scores(data).iloc[0]
    actual, predicted = data.actual, data.prediction
    probs = data[["prob_a", "prob_b", "prob_c"]].to_numpy()
    assert result.n == 4
    assert result.accuracy == metrics.accuracy_score(actual, predicted)
    assert result.balanced_accuracy == metrics.balanced_accuracy_score(
        actual, predicted
    )
    assert result.macro_f1 == pytest.approx(
        metrics.f1_score(actual, predicted, average="macro")
    )
    assert result.log_loss == pytest.approx(metrics.log_loss(actual, probs))
    assert result.brier == pytest.approx((0.06 + 0.24 + 0.86 + 1.46) / 4)


@pytest.mark.parametrize(
    "change",
    [
        {"classes": ["a"]},
        {"classes": ["blue", "blue"]},
        {"classes": "rgb"},
        {"classes": [True, 2]},
        {"classes": [1, "two"]},
        {"classes": ["one", "two"]},
        {"models": {}},
        {"models": {"tree": tree.DecisionTreeRegressor()}},
        {"models": {"": dummy.DummyClassifier()}},
        {"horizon": False},
        {"lags": (0,)},
        {"lags": ()},
        {"lags": (1, 1)},
        {"calendar": 1},
        {"max_history": 1},
    ],
)
def test_invalid_parameters(change):
    with pytest.raises(ValueError):
        fc.predict_proba(_data(), **(_options() | change))


@pytest.mark.parametrize(
    "change",
    [
        {"prediction": "z"},
        {"actual": None},
        {"model": None},
        {"prob_a": -1.0},
        {"prob_a": np.nan},
        {"prob_b": 0.9},
        {"prob_c": "yes"},
    ],
)
def test_invalid_scoring(change):
    with pytest.raises(ValueError):
        fc.classification_scores(_predictions().assign(**change))


def test_invalid_tables():
    with pytest.raises(ValueError):
        fc.classification_scores(_predictions(), by=("model",))
    with pytest.raises(ValueError):
        fc.classification_scores(_predictions().drop(columns="model"))
    with pytest.raises(ValueError):
        fc.predict_proba(_data().drop(columns="y"), **_options())
    with pytest.raises(ValueError):
        fc.predict_proba(_data().assign(y=1.1), **_options())
    past = fc.backtest_classification(_data(), **_options(), windows=1)
    with pytest.raises(ValueError):
        fc.classification_scores(pd.concat([past, past]))


@pytest.mark.parametrize("defect", ["classes", "columns", "sum"])
def test_invalid_classifier(defect):
    """Rejects malformed output before probabilities reach a user."""

    class Broken(base.ClassifierMixin, base.BaseEstimator):
        """Provides a classifier with corrupt output."""

        def fit(self, features, labels):
            """Mimics an estimator with unknown label codes."""
            assert len(features) == len(labels)
            self.classes_ = np.unique(labels) + int(defect == "classes")
            return self

        def predict_proba(self, features):
            """Returns unnormalized or incomplete probabilities."""
            return np.ones((len(features), 2 if defect == "columns" else 3))

    with pytest.raises(ValueError):
        fc.predict_proba(
            _data(), {"bad": Broken()}, classes=_CLASSES, horizon=2
        )


def test_training_uses_only_released_lags_and_known_inputs():
    """Records lag and publication delays for hand-checked issue dates."""
    observed = []

    class Recorder(base.ClassifierMixin, base.BaseEstimator):
        """Saves the full design passed to each direct model."""

        def fit(self, features, labels):
            """Record the encoded features before prediction."""
            observed.append(features)
            self.classes_ = np.unique(labels)
            return self

        def predict_proba(self, features):
            """Return a uniform forecast."""
            count = len(self.classes_)
            return np.full((len(features), count), 1 / count)

    data = _data().iloc[:10].copy()
    data["available_at"] = data.ds + np.timedelta64(1, "D")
    data["known_at"] = pd.Timestamp("2022")
    data.loc[5, "known_at"] = data.ds.iloc[4]
    data["schedule"] = np.arange(len(data))
    data.loc[8:, "y"] = None
    fc.predict_proba(
        data,
        {"record": Recorder()},
        classes=_CLASSES,
        horizon=2,
        known=("schedule",),
        lags=(1,),
        calendar=False,
    )
    # The last observed label is unpublished at the live origin. Label 5
    # was known at origin 5 but not strictly before origin 4.
    assert len(observed) == 2
    one, two = observed[0], observed[1]
    np.testing.assert_array_equal(one[:, -1], [2, 3, 4, 5, 6])
    np.testing.assert_array_equal(two[:, -1], [3, 4, 6])
    np.testing.assert_array_equal(two[:, :3], np.eye(3)[[0, 1, 0]])
    assert np.all(one[:, -2] == 1)
