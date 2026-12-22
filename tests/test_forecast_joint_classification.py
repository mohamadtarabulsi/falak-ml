# SPDX-License-Identifier: SUL-1.0
"""Checks simultaneous states, path alignment and chronological scoring."""

import numpy as np
import pandas as pd
import pytest
from sklearn import tree

from falak_ml import forecast

_STATES = {
    "idle": {"pump": "off", "rate": 0},
    "active": {"pump": "on", "rate": 8},
    "jam": {"pump": "on", "rate": 0},
    "surge": {"pump": "on", "rate": 12},
}
_SETTINGS = dict(horizon=3, lags=(1, 2), calendar=False)
_OPTIONS = dict(states=_STATES, **_SETTINGS)


def _panel():
    rng = np.random.default_rng(202)
    labels = rng.choice(["idle", "active", "jam"], 120)
    data = pd.DataFrame([_STATES[label] for label in labels])
    data["ds"] = pd.date_range("2022", periods=len(labels))
    return data, labels


@pytest.mark.parametrize("chain", [True, False])
def test_joint_and_marginal_probabilities(chain):
    """Recovers scalar state results and exact sums over legal combinations."""
    frame, labels = _panel()
    original = frame.copy()
    model = forecast.fit_joint_classification(frame, chain=chain, **_OPTIONS)
    assert isinstance(model, forecast.FittedJointClassification)
    assert model.classes == {"pump": ("off", "on"), "rate": (0, 8, 12)}
    assert model.origin == frame.ds.iat[-1] + pd.Timedelta(days=1)
    manual = forecast.fit_classification(
        frame[["ds"]].assign(y=labels),
        classes=tuple(_STATES),
        chain=chain,
        **_SETTINGS,
    )
    assert model.horizon == manual.horizon
    pd.testing.assert_frame_equal(
        model.validation_report(), manual.validation_report()
    )
    table = model.predict_proba()
    pd.testing.assert_frame_equal(table, manual.predict_proba())
    assert table.prob_surge.eq(0).all()
    marginals = model.predict_marginals()
    rate = marginals["rate"]
    pump = marginals["pump"]
    np.testing.assert_allclose(rate.prob_0, table.prob_idle + table.prob_jam)
    np.testing.assert_allclose(rate.prob_8, table.prob_active)
    np.testing.assert_allclose(pump.prob_on, table.prob_active + table.prob_jam)
    assert rate.prob_12.eq(0).all()
    assert rate.reference.eq(frame.rate.iat[-1]).all()
    assert pump.reference.eq(frame.pump.iat[-1]).all()
    pd.testing.assert_frame_equal(original, frame)


def test_aligned_paths_across_series_and_targets():
    """A single draw drives all components of a state across time."""
    frame, _ = _panel()
    panel = pd.concat(
        [
            frame.assign(unique_id="A"),
            frame.iloc[::-1].assign(unique_id="B", ds=frame.ds.to_numpy()),
        ]
    )
    model = forecast.fit_joint_classification(panel, **_OPTIONS)
    paths = model.sample_paths(num_samples=12000, seed=7)
    raw = model.joint.sample_paths(num_samples=12000, seed=7)
    keys = ["unique_id", "ds", "sample"]
    for key, table in paths.items():
        pd.testing.assert_frame_equal(table[keys], raw[keys])
        values = raw.prediction.map({k: v[key] for k, v in _STATES.items()})
        assert values.eq(table.prediction).all()
    rate = paths["rate"].prediction
    pump = paths["pump"].prediction
    assert not (rate.ne(0) & pump.eq("off")).any()
    empirical = raw.assign(active=rate.eq(8)).groupby(keys[:2]).active.mean()
    expected = model.predict_marginals()["rate"].set_index(keys[:2]).prob_8
    np.testing.assert_allclose(empirical, expected, atol=0.02)


def test_published_vectors_and_held_out_scores():
    """Changes to unreleased rows and actuals cannot affect forecasts."""
    panel, _ = _panel()
    panel["meter"] = panel.ds + pd.Timedelta(days=1)
    releases = {"pump": "ds_clock", "rate": "meter"}
    panel["ds_clock"] = panel.ds
    options = dict(windows=3, step=1, releases=releases, **_OPTIONS)
    output = forecast.backtest_joint_classification(panel, **options)
    changed = panel.copy()
    changed.loc[changed.index[-4:], "pump"] = "on"
    changed.loc[changed.index[-4:], "rate"] = 12
    repeat = forecast.backtest_joint_classification(changed, **options)
    assert output.keys() == {"joint", "pump", "rate"}
    for key, table in output.items():
        assert table.bridge.eq(1).all()
        assert (table.available_at == table.ds + pd.Timedelta(days=1)).all()
        assert ("conditional_log_loss" in table) == (key == "joint")
        assert not forecast.classification_scores(table).empty
        columns = list(table.filter(regex="^prob_")) + [
            "prediction",
            "reference",
        ]
        pd.testing.assert_frame_equal(table[columns], repeat[key][columns])
        if key != "joint":
            expected = panel.set_index("ds").loc[table.ds, key].to_numpy()
            np.testing.assert_array_equal(table.actual, expected)
    assert repeat["joint"].iloc[-3:].actual.eq("surge").all()


def test_policy_known_at_and_future_rows():
    """Covers integer state labels, custom heads and future-only plans."""
    data, _ = _panel()
    data["unique_id"] = "A"
    data["policy"] = np.arange(len(data)) % 3
    data["known_at"] = data.ds - pd.Timedelta(days=14)
    options = dict(
        states=dict(enumerate(_STATES.values(), start=-1)),
        known=("policy",),
        estimator=tree.DecisionTreeClassifier(max_depth=2, random_state=0),
        **_SETTINGS,
    )
    model = forecast.fit_joint_classification(data, **options)
    future = model.make_future_dataframe().assign(
        policy=1, known_at=data.ds.iat[-1]
    )
    expected = model.predict_proba(future=future)
    assert "prob_-1" in expected
    assert model.predict_marginals(future=future)["pump"].shape[0] == 3
    with pytest.raises(ValueError, match="known_at|available"):
        model.predict_proba(future=future.assign(known_at=model.origin))
    panel = pd.concat([data, future], ignore_index=True)
    model = forecast.fit_joint_classification(panel, **options)
    pd.testing.assert_frame_equal(expected, model.predict_proba(future=future))


@pytest.mark.parametrize(
    "states,match",
    [
        ({}, "joint states"),
        ({0: 1, 1: 2}, "target names"),
        ({"a": {"x": 1}, "b": {"y": 2}}, "same two"),
        (dict(_STATES, repeat=_STATES["idle"]), "same combination"),
        (dict(_STATES, typo={"pump": "on", "rate": False}), "integer classes"),
        (dict(_STATES, typo={"pump": 1, "rate": 4}), "integer classes"),
    ],
)
def test_bad_states(states, match):
    """Invalid state declarations fail before fitting."""
    with pytest.raises(ValueError, match=match):
        forecast.fit_joint_classification(_panel()[0], states=states, horizon=1)


def test_impossible_and_partial_observations():
    """Rejects invalid combinations, incomplete vectors and leaking inputs."""
    panel, _ = _panel()
    with pytest.raises(ValueError, match="distinct"):
        forecast.fit_joint_classification(panel, known=("rate",), **_OPTIONS)
    with pytest.raises(ValueError, match="states"):
        forecast.fit_joint_classification(panel, classes=(1, 2), **_OPTIONS)
    panel.loc[0, ["pump", "rate"]] = ["off", 8]
    with pytest.raises(ValueError, match="combination"):
        forecast.fit_joint_classification(panel, **_OPTIONS)
    panel.loc[0, "pump"] = None
    with pytest.raises(ValueError, match="observed rows"):
        forecast.fit_joint_classification(panel, **_OPTIONS)


def test_sampling_captures_contemporaneous_dependence():
    """Combining accurate marginals independently can produce illegal pairs."""
    frame, _ = _panel()
    joint = forecast.fit_joint_classification(frame, **_OPTIONS)
    separate = forecast.fit_multivariate_classification(
        frame, classes=joint.classes, **_SETTINGS
    )

    def invalid_rate(model):
        paths = model.sample_paths(num_samples=4000, seed=7)
        off = paths["pump"].prediction.eq("off")
        flowing = paths["rate"].prediction.ne(0)
        return (off & flowing).mean()

    assert invalid_rate(separate) > 0.02
    assert invalid_rate(joint) == 0
