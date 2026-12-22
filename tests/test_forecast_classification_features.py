# SPDX-License-Identifier: SUL-1.0
"""Checks what each direct classifier sees at training and prediction time."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base
from sklearn import dummy
from sklearn import linear_model
from sklearn import neighbors

from falak_ml.forecast import classification as fc


def _data():
    """Ten outcomes with a one-day delay and one announced future value."""
    dates = pd.date_range("2025", periods=11)
    frame = pd.DataFrame(
        {
            "ds": dates,
            "y": [0, 1] * 5 + [None],
            "available_at": dates + pd.Timedelta(1, "D"),
            "x": 10.0 + np.arange(11),
            "z": 20.0 + np.arange(11),
            "known_at": pd.Timestamp("2024"),
            "meter": 30.0 + np.arange(11),
            "capacity": 5.0,
            "district": "east",
            "weight": 1.0 + np.arange(11),
        }
    )
    # Training at this exact timestamp cannot use z.
    frame.loc[4, "known_at"] = dates[4]
    frame.loc[9:, ["x", "meter", "capacity", "weight"]] = np.nan
    frame.loc[9:, "district"] = None
    frame.loc[9, "z"] = np.nan
    frame.loc[9, "known_at"] = pd.NaT
    frame.loc[10, "available_at"] = pd.NaT
    return frame


def _options():
    return dict(
        classes=(0, 1, 2),
        horizon=2,
        lags=(1,),
        calendar=False,
        known=("x", "z"),
        known_by_horizon={1: ("z",), 2: ()},
        static=("capacity",),
        categorical=("district",),
        past=("meter",),
        sample_weight="weight",
    )


def test_design_matches_hand_built_examples():
    """A publication gap shifts the lags but not target dates or weights."""
    fitted = []
    live = []

    class Recorder(base.ClassifierMixin, base.BaseEstimator):
        """Captures the training and prediction matrices on each cloned fit."""

        def fit(self, features, labels, sample_weight=None):
            """Records aligned examples."""
            self.classes_ = np.unique(labels)
            fitted.append((features, labels, sample_weight))
            return self

        def predict_proba(self, features):
            """Saves the matrix and returns a valid two-class distribution."""
            live.append(features)
            return np.array([[0.25, 0.75]])

    frame = _data().sample(frac=1, random_state=4)
    result = fc.predict_proba(frame, {"log": Recorder()}, **_options())
    assert result.bridge.tolist() == [1, 1]
    assert result.prediction.tolist() == [1, 1]
    assert result.prob_2.eq(0).all()
    assert len(fitted) == len(live) == 2
    for lead, (features, labels, weights) in enumerate(fitted, 1):
        expected = []
        targets = []
        for origin in range(2, 10 - lead):
            if lead == 1 and origin == 4:
                continue
            last = origin - 2
            lag = [1 - last % 2, last % 2, 0]
            known = [20 + origin] if lead == 1 else []
            expected.append([*lag, 1, *known, 30 + last, 5, 1])
            targets.append(origin + lead - 1)
        np.testing.assert_array_equal(features, expected)
        np.testing.assert_array_equal(labels, np.array(targets) % 2)
        np.testing.assert_array_equal(weights, np.array(targets) + 1)
    np.testing.assert_array_equal(live[0], [[1, 0, 0, 1, 30, 38, 5, 1]])
    np.testing.assert_array_equal(live[1], [[1, 0, 0, 1, 38, 5, 1]])


def test_direct_weighted_priors():
    """Hand-compute priors with different eligible target sets by lead."""
    data = _data()
    data.loc[6, "weight"] = 0
    model = {"prior": dummy.DummyClassifier()}
    future = fc.predict_proba(data, model, **_options())
    # Eligible targets after applying release and weight filters.
    for i, rows in enumerate(([2, 3, 5, 7, 8], [3, 4, 5, 7, 8])):
        expected = np.average(data.y.iloc[rows], weights=data.weight.iloc[rows])
        assert future.prob_1.iloc[i] == pytest.approx(expected)
    data.loc[data.y == 1, "weight"] = 0
    future = fc.predict_proba(data, model, **_options())
    assert future.prob_0.eq(1).all()


def test_unpublished_values_never_used():
    """Late weights or metadata and unrequested future columns are ignored."""
    data = _data()
    options = _options()
    before = fc.predict_proba(data, **options)
    data.loc[9:, ["x", "meter", "capacity", "weight"]] = -100
    data.loc[9:, "district"] = "unseen"
    data.loc[9, "z"] = -1
    data.loc[9, "known_at"] = data.ds.iloc[-1]
    data.loc[9, "y"] = 2
    after = fc.predict_proba(data, **options)
    pd.testing.assert_frame_equal(before, after)


def test_multi_series_rolling_and_live():
    """The three public entry points agree with a rolling history limit."""
    first = _data().assign(unique_id="first")
    second = first.assign(unique_id="second", district="west", capacity=10)
    second["y"] = 1 - first.y
    data = pd.concat([first, second], ignore_index=True).sample(
        frac=1, random_state=12
    )
    original = data.copy()
    options = _options()
    options.update(
        models={"logistic": linear_model.LogisticRegression(max_iter=1000)},
        max_history=6,
        calendar=True,
    )
    # The backtest includes day 10, which needs no known values at lead 2.
    result = fc.run_classification(data, windows=2, step=1, **options)
    past = fc.backtest_classification(
        data.dropna(subset="y"), windows=2, step=1, **options
    )
    live = fc.predict_proba(data, **options)
    pd.testing.assert_frame_equal(data, original)
    pd.testing.assert_frame_equal(result.backtest, past)
    pd.testing.assert_frame_equal(result.future, live)
    assert live.unique_id.tolist() == ["first", "first", "second", "second"]
    assert result.leaderboard.n.tolist() == [8]
    assert np.isfinite(result.leaderboard.log_loss).all()
    np.testing.assert_allclose(live[["prob_0", "prob_1"]].sum(axis=1), 1)


def test_current_known_release_strict():
    """Equality at the forecast issue time is too late."""
    frame = _data()
    frame.loc[10, "known_at"] = frame.ds.iloc[-1]
    with pytest.raises(ValueError, match="strictly before"):
        fc.predict_proba(frame, **_options())


def test_no_eligible_targets():
    """Zero weight can remove all examples of the second lead alone."""
    frame = _data()
    frame.loc[3:, "weight"] = 0
    with pytest.raises(ValueError, match="No eligible.*lead 2"):
        fc.predict_proba(frame, **_options())


@pytest.mark.parametrize(
    ("override", "error"),
    [
        (
            {"models": {"knn": neighbors.KNeighborsClassifier()}},
            "sample_weight",
        ),
        ({"known_by_horizon": {3: ()}}, "Unfitted lead"),
        ({"known_by_horizon": {1: ("meter",)}}, "distinct subset"),
        ({"past": ("z",)}, "distinct"),
        ({"sample_weight": "meter"}, "separate"),
        ({"sample_weight": "missing"}, "separate"),
        ({"sample_weight": "z"}, "separate"),
    ],
)
def test_invalid_feature_configs(override, error):
    """Invalid role combinations fail before fitting."""
    with pytest.raises(ValueError, match=error):
        fc.predict_proba(_data(), **(_options() | override))


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("meter", np.inf),
        ("district", "west"),
        ("capacity", 30),
        ("weight", -1),
        ("weight", np.nan),
        ("z", np.nan),
    ],
)
def test_bad_observed_input(column, value):
    """Failures on released rows cannot be silently converted to classes."""
    data = _data()
    data.loc[5, column] = value
    with pytest.raises(ValueError):
        fc.predict_proba(data, **_options())


def test_truncated_history_keeps_earlier_publication_barrier():
    """An older missing publication also blocks retained training examples."""
    data = pd.DataFrame(
        {"ds": pd.date_range("2025", periods=10), "y": [0, 1] * 5}
    )
    data["available_at"] = data.ds
    data.loc[0, "available_at"] = data.ds.iloc[8]
    future = fc.predict_proba(
        data,
        {"prior": dummy.DummyClassifier()},
        classes=(0, 1),
        horizon=1,
        lags=(1,),
        max_history=5,
    )
    # Only the final origin has a published prefix, even though days 6-10
    # were released promptly. Its training label is 1.
    assert future.prob_1.iloc[0] == 1
