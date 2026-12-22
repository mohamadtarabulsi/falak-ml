# SPDX-License-Identifier: SUL-1.0
"""Numerical, temporal and persistence checks for nominal trajectories."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.forecast import classification
from falak_ml.forecast import fitted_classification as fc

_CLASSES = ("high", "in service", "down")
_COLS = [f"prob_{label}" for label in _CLASSES]


def _history(labels=_CLASSES, size=120):
    """A noisy series with repeated nominal states."""
    rng = np.random.default_rng(424)
    indices = rng.integers(0, len(labels), size // 3)
    return pd.DataFrame(
        {
            "ds": pd.date_range("2024", periods=size),
            "y": np.repeat(np.asarray(labels, dtype=object)[indices], 3),
        }
    )


def _model():
    return pipeline.make_pipeline(
        preprocessing.StandardScaler(),
        linear_model.LogisticRegression(max_iter=1000),
    )


@pytest.mark.parametrize("labels", [_CLASSES, (10**16 + 1, -23)])
def test_chain_matches_explicit_enumeration(labels, tmp_path):
    """Rebuild each conditional logistic model and enumerate every path."""
    history = _history(labels)
    fitted = fc.fit_classification(
        history, classes=labels, horizon=2, lags=(1,), calendar=False
    )
    path = tmp_path / "chain.json"
    fitted.save(path)
    restored = fc.load_classification(path)
    assert restored.classes == labels
    assert restored.horizon == 2
    assert restored.origin == history.ds.max() + pd.Timedelta(days=1)
    result = restored.predict_proba()
    pd.testing.assert_frame_equal(result, fitted.predict_proba())
    codes = np.array([labels.index(x) for x in history.y])
    states = np.eye(len(labels))
    encoded = states[codes]
    start = _model().fit(encoded[:-1], codes[1:])
    following = _model().fit(np.c_[encoded[:-2], encoded[1:-1]], codes[2:])
    first = start.predict_proba(encoded[-1:])[0]
    latest = np.tile(encoded[-1], (len(labels), 1))
    transitions = following.predict_proba(np.c_[latest, states])
    columns = [f"prob_{x}" for x in labels]
    joint = first[:, None] * transitions
    np.testing.assert_allclose(result[columns], [first, joint.sum(axis=0)])
    draws = restored.sample_paths(num_samples=40000, seed=8)
    samples = draws.pivot(
        index="sample", columns="horizon", values="prediction"
    )
    empirical = np.array(
        [
            [((samples[1] == x) & (samples[2] == y)).mean() for y in labels]
            for x in labels
        ]
    )
    np.testing.assert_allclose(empirical, joint, atol=0.009)
    pd.testing.assert_frame_equal(
        fitted.sample_paths(seed=7), restored.sample_paths(seed=7)
    )
    last = labels[-1]
    future = fitted.make_future_dataframe().assign(y=last)
    truth = pd.concat([history, future.drop(columns="unique_id")])
    scored = fc.backtest_class_paths(
        truth, classes=labels, horizon=2, lags=(1,), calendar=False, windows=1
    )
    np.testing.assert_allclose(
        scored.conditional_log_loss.sum(), -np.log(joint[-1, -1])
    )


def _panel():
    """Two release clocks, shuffled rows and both fixed and varying features."""
    data = pd.concat([_history(), _history(_CLASSES[::-1])], ignore_index=True)
    index = np.arange(len(data))
    group = index < 120
    data["unique_id"] = np.where(group, "A", "A.1")
    data["available_at"] = data.ds + pd.to_timedelta(np.where(group, 2, 1), "D")
    data["known_at"] = data.ds - pd.Timedelta(days=10)
    data["capacity"] = np.cos(index)
    data["tariff"] = np.sin(index)
    data["sensor"] = index % 4
    data["weight"] = index % 7
    data["sites"] = np.where(group, 23, 11)
    data["zone"] = np.where(group, "north", "south")
    return data.sample(frac=1, random_state=2)


def _options():
    return dict(
        classes=_CLASSES,
        horizon=3,
        known=("tariff", "capacity"),
        known_by_horizon={1: ("capacity",), 2: (), 3: ("capacity", "tariff")},
        past=("sensor",),
        static=("sites",),
        categorical=("zone",),
        sample_weight="weight",
        max_history=60,
    )


def test_direct_matches_independent_estimator():
    """Folded logit coefficients match a freshly evaluated sklearn pipeline."""
    data = _panel().drop(columns="weight")
    options = _options()
    del options["sample_weight"]
    expected = classification.backtest_classification(
        data, models={"direct": _model()}, windows=2, **options
    )
    result = fc.backtest_class_paths(data, windows=2, chain=False, **options)
    keys = ["unique_id", "ds"]
    actual = result.sort_values(keys)
    target = expected.sort_values(keys)
    np.testing.assert_allclose(actual[_COLS], target[_COLS], atol=1e-9)
    probs = np.array(
        [row[f"prob_{row.actual}"] for _, row in actual.iterrows()]
    )
    np.testing.assert_allclose(actual.conditional_log_loss, -np.log(probs))


def test_releases_and_known_scenarios(tmp_path):
    """Unavailable outcomes, past readings and metadata cannot affect a fit."""
    data = _panel()
    options = _options()
    result = fc.backtest_class_paths(data, windows=1, **options)
    assert result.bridge.eq(2).all()
    assert result.n_train.eq(60).all()
    assert classification.classification_scores(result).n.item() == 6
    origin = result.origin.iat[0]
    late = data.available_at >= origin
    data.loc[late, "y"] = "down"
    data.loc[late, ["sensor", "sites", "weight"]] = -10
    data.loc[late, "zone"] = "other"
    repeat = fc.backtest_class_paths(data, windows=1, **options)
    np.testing.assert_array_equal(result[_COLS], repeat[_COLS])
    fitted = fc.fit_classification(data[data.ds < origin], **options)
    path = tmp_path / "classifier.json"
    fitted.save(path)
    model = fc.load_classification(path)
    future = data[data.ds >= origin].copy()
    with pytest.raises(ValueError, match="Supply future"):
        model.predict_proba()
    values = model.predict_proba(future=future)
    np.testing.assert_array_equal(result[_COLS], values[_COLS])
    pd.testing.assert_frame_equal(
        model.sample_paths(future=future), fitted.sample_paths(future=future)
    )
    future.loc[future.ds == origin, "tariff"] = np.nan
    future.loc[future.ds == origin + pd.Timedelta(days=1), "known_at"] = pd.NaT
    pd.testing.assert_frame_equal(values, model.predict_proba(future=future))
    future.loc[future.ds == origin, "capacity"] = 1000
    scenario = model.predict_proba(future=future)
    assert not np.allclose(scenario[_COLS], values[_COLS])
    future.loc[future.ds == origin, "known_at"] = origin
    with pytest.raises(ValueError, match="known_at"):
        model.sample_paths(future=future)


def test_inactive_states_and_bad_settings():
    """A constant training label yields a point mass at its vocabulary index."""
    data = _history().assign(y="in service")
    options = dict(classes=_CLASSES, horizon=3)
    model = fc.fit_classification(data, **options)
    assert model.predict_proba()["prob_in service"].eq(1).all()
    assert model.sample_paths().prediction.eq("in service").all()
    for kwargs in (dict(seed=True), dict(seed=-1), dict(num_samples=0)):
        with pytest.raises(ValueError):
            model.sample_paths(**kwargs)
    with pytest.raises(ValueError, match="No future"):
        model.predict_proba(future=data)
    for kwargs in (
        dict(chain=1),
        dict(inverse_penalty=0),
        dict(inverse_penalty=np.nan),
    ):
        with pytest.raises(ValueError):
            fc.fit_classification(data, **options, **kwargs)
    with pytest.raises(ValueError, match="column y"):
        fc.fit_classification(data.drop(columns="y"), **options)


def test_archive_validation(tmp_path):
    """Reject silent numeric coercions, invalid shapes and unknown metadata."""
    path = tmp_path / "classifier.json"
    fc.fit_classification(_history(), classes=_CLASSES, horizon=2).save(path)
    contents = path.read_text(encoding="utf-8")
    malformed = ['{"a":0,"a":1}']
    for changes in (
        {"format": "other"},
        {"ids": [""]},
        {"ids": False},
        {"reference": [True]},
        {"bridge": -1},
        {"classes": ["a", "a", "b"]},
        {"dates": [1, 2]},
        {"n_train": 1},
    ):
        malformed.append(json.dumps(json.loads(contents) | changes))
    for changes in (
        {"names": ["ds"]},
        {"unexpected": []},
        {"active": [1, 0]},
        {"active": [3]},
        {"states": []},
        {"base": [[0, True, 0]]},
        {"base": [[0, np.inf, 0]]},
        {"slopes": [["a", 1, 2]]},
    ):
        raw = json.loads(contents)
        raw["heads"][1].update(changes)
        malformed.append(json.dumps(raw))
    for record in malformed:
        path.write_text(record, encoding="utf-8")
        with pytest.raises(ValueError):
            fc.load_classification(path)
