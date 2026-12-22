# SPDX-License-Identifier: SUL-1.0
"""Compares results with DoubleML, pysyncon and azcausal if installed."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml.effects import _counterfactuals
from falak_ml.effects import _estimates
from falak_ml.effects import _hidden
from falak_ml.effects import _nuisances
from falak_ml.effects import _scores


def _rows(two: bool):
    rng = np.random.default_rng(0)
    inputs = rng.normal(size=(800, 3))
    if two:
        chance = 1 / (1 + np.exp(-inputs[:, 0]))
        treatment = (rng.uniform(size=800) < chance).astype(float)
    else:
        treatment = inputs[:, 0] + rng.normal(size=800)
    outcome = 2 * treatment + inputs @ [3.0, 1.0, 0.0] + rng.normal(size=800)
    folds = np.arange(800) % 4
    splits = [
        (np.flatnonzero(folds != fold), np.flatnonzero(folds == fold))
        for fold in range(4)
    ]
    return inputs, treatment, outcome, splits


def _held(model, inputs, target, splits, used, chance=False) -> np.ndarray:
    found = np.empty(len(target))
    for train, test in splits:
        train = train[used[train]]
        model.fit(inputs[train], target[train])
        found[test] = (
            model.predict_proba(inputs[test])[:, 1]
            if chance
            else model.predict(inputs[test])
        )
    return found


def _guesses(two, inputs, treatment, outcome, splits) -> _nuisances.Guesses:
    """Predicts with the same models and splits as the other library."""
    line = linear_model.LinearRegression()
    if not two:
        every = np.ones(800, dtype=bool)
        usual = _held(line, inputs, outcome, splits, every)
        amount = _held(line, inputs, treatment, splits, every)
        return _nuisances.Guesses(usual, usual, amount)
    odds = linear_model.LogisticRegression()
    return _nuisances.Guesses(
        _held(line, inputs, outcome, splits, treatment == 0),
        _held(line, inputs, outcome, splits, treatment == 1),
        _held(odds, inputs, treatment, splits, treatment >= 0, True),
    )


def _package_data(package, inputs, treatment, outcome):
    return package.DoubleMLData.from_arrays(inputs, outcome, treatment)


def test_two_values_match_doubleml() -> None:
    """The AIPW effect and error equal those of DoubleML."""
    package = pytest.importorskip("doubleml")
    inputs, treatment, outcome, splits = _rows(True)
    line = linear_model.LinearRegression()
    odds = linear_model.LogisticRegression()
    guesses = _guesses(True, inputs, treatment, outcome, splits)
    rows = _nuisances.Rows(pd.DataFrame(), (), treatment, outcome, True)
    ours = _scores.doubly_robust(_scores.Comparison(rows, guesses))
    theirs = package.DoubleMLIRM(
        _package_data(package, inputs, treatment, outcome),
        line,
        odds,
        n_folds=4,
        normalize_ipw=True,
    )
    theirs.set_sample_splitting([splits])
    theirs.fit()
    assert ours.effect == pytest.approx(theirs.coef[0], abs=0.01)
    assert ours.error == pytest.approx(theirs.se[0], rel=0.05)


def test_amounts_match_doubleml() -> None:
    """The slope of the leftovers equals the partly linear model."""
    package = pytest.importorskip("doubleml")
    inputs, treatment, outcome, splits = _rows(False)
    line = linear_model.LinearRegression()
    guesses = _guesses(False, inputs, treatment, outcome, splits)
    rows = _nuisances.Rows(pd.DataFrame(), (), treatment, outcome, False)
    ours = _scores.double_ml(_scores.Comparison(rows, guesses))
    theirs = package.DoubleMLPLR(
        _package_data(package, inputs, treatment, outcome),
        line,
        line,
        n_folds=4,
    )
    theirs.set_sample_splitting([splits])
    theirs.fit()
    assert ours.effect == pytest.approx(theirs.coef[0], rel=1e-6)
    assert ours.error == pytest.approx(theirs.se[0], rel=0.01)


def test_hidden_cause_strength_matches_doubleml() -> None:
    """The strength that erases an effect equals DoubleML's value."""
    package = pytest.importorskip("doubleml")
    for two in (True, False):
        inputs, treatment, outcome, splits = _rows(two)
        line = linear_model.LinearRegression()
        odds = linear_model.LogisticRegression()
        kind = package.DoubleMLIRM if two else package.DoubleMLPLR
        theirs = kind(
            _package_data(package, inputs, treatment, outcome),
            line,
            odds if two else line,
            n_folds=4,
        )
        theirs.set_sample_splitting([splits])
        theirs.fit()
        theirs.sensitivity_analysis()
        guesses = _guesses(two, inputs, treatment, outcome, splits)
        rows = _nuisances.Rows(pd.DataFrame(), (), treatment, outcome, two)
        comparison = _scores.Comparison(rows, guesses)
        ours = _scores.adjusted(comparison).effect
        need = _hidden.needed(ours, _scores.exposure(comparison, ours))
        value = theirs.sensitivity_params["rv"][0]
        assert need == pytest.approx(value, rel=0.03)


def _others(seed: int) -> tuple[_counterfactuals.Case, pd.DataFrame]:
    """Provides one place with an event after 60 dates and ten without."""
    rng = np.random.default_rng(seed)
    common = rng.normal(size=(80, 2)).cumsum(axis=0)
    values = 100 + common @ rng.uniform(size=(2, 11))
    values = values + rng.normal(size=(80, 11))
    values[60:, 0] += 6
    dates = pd.date_range("2024-01-01", periods=80)
    table = pd.DataFrame(values, index=dates, columns=list("abcdefghijk"))
    case = _counterfactuals.Case(values[:, 0], values[:, 1:], 60, 1, dates, 7)
    return case, table


def test_synthetic_control_is_no_worse_than_pysyncon() -> None:
    """Both solve the same problem, so the better fit to the past wins."""
    package = pytest.importorskip("pysyncon")
    case, table = _others(0)
    past = table.iloc[:60]
    model = package.Synth()
    model.fit(
        X0=past.drop(columns="a"),
        X1=past["a"],
        Z0=past.drop(columns="a"),
        Z1=past["a"],
        custom_V=np.full(60, 1 / 60),
    )
    theirs = model.weights(round=9, threshold=0).to_numpy()
    ours = _counterfactuals.synthetic_control(case).weights
    target, others = case.before
    misses = [np.sum((target - others @ item) ** 2) for item in (ours, theirs)]
    assert misses[0] <= misses[1] * (1 + 1e-6)
    assert misses[0] == pytest.approx(misses[1], rel=0.1)
    assert ours.min() >= 0 and ours.sum() == pytest.approx(1)


def test_shape_comparisons_match_azcausal() -> None:
    """Synthetic and plain difference in differences equal azcausal's."""
    panels = pytest.importorskip("azcausal.core.panel")
    did = pytest.importorskip("azcausal.estimators.panel.did")
    sdid = pytest.importorskip("azcausal.estimators.panel.sdid")
    for seed in range(3):
        case, table = _others(seed)
        given = pd.DataFrame(0, index=table.index, columns=table.columns)
        given.iloc[60:, 0] = 1
        panel = panels.CausalPanel(dict(intervention=given, outcome=table))
        panel.setup()
        for method, theirs in (
            (_counterfactuals.synthetic_did, sdid.SDID()),
            (_counterfactuals.same_change, did.DID()),
        ):
            gaps = (case.target - method(case).expected)[60:]
            effect = theirs.fit(panel).effect.value
            assert gaps.mean() == pytest.approx(effect, abs=0.01)


def test_middle_grows_with_disagreement() -> None:
    """Repeats that disagree make the joint error larger."""
    same = [_estimates.Estimate(1.0, 0.5)] * 3
    apart = [_estimates.Estimate(value, 0.5) for value in (0.0, 1.0, 3.0)]
    assert _estimates.middle(same).error == pytest.approx(0.5)
    assert _estimates.middle(apart).effect == 1
    assert _estimates.middle(apart).error == pytest.approx(np.sqrt(1.25))
