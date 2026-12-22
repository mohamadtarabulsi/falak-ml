# SPDX-License-Identifier: SUL-1.0
"""Checks NB2 fits, marginal count CDFs and conditional simulations."""

import types

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml import forecast
from falak_ml.forecast import _nb_regression as law
from falak_ml.forecast.negative_binomial import (
    negative_binomial_model,
    negative_binomial_quantiles,
    negative_binomial_samples,
)

_LAG = dict(lags=(1,), windows=(), ewm=(), calendar=False)


def _frame(counts, steps=1):
    dates = pd.date_range("2024-01-01", periods=len(counts) + steps)
    return (
        pd.DataFrame(dict(unique_id="item", ds=dates[:-steps], y=counts)),
        pd.DataFrame(dict(unique_id="item", ds=dates[-steps:])),
    )


def _flat_design():
    # Every input is zero, every label either zero or four.
    history, future = _frame([0, 0])
    other = history.assign(unique_id="other", y=[0, 4])
    return pd.concat([other, history]), pd.concat(
        [future, future.assign(unique_id="other")]
    )


@pytest.mark.parametrize("alpha", [0, 0.7])
def test_direct_lags_and_known_prices_against_statsmodels(alpha):
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(392)
    prices = rng.uniform(1, 3, 303)
    y = rng.negative_binomial(2, prices[:-3] / 4)
    history, future = _frame(y, steps=3)
    history["price"] = prices[:-3]
    future["price"] = prices[-3:]
    inputs = dict(dispersion=alpha, penalty=0, **_LAG)
    model = negative_binomial_model(**inputs)
    point = model(history, future, freq="D")
    levels = [0.05, 0.5, 0.95]
    quantiles = negative_binomial_quantiles(levels, **inputs)
    forecasted = quantiles(history, future, freq="D")
    for lead in range(1, 4):
        family = (
            sm.families.NegativeBinomial(alpha=alpha)
            if alpha
            else sm.families.Poisson()
        )
        x = np.column_stack([y[:-lead], prices[lead:-3]])
        fit = sm.GLM(y[lead:], sm.add_constant(x), family=family).fit(tol=1e-11)
        design = [[1, y[-1], future.price.iloc[lead - 1]]]
        mean = fit.predict(design).item()
        assert point.prediction.iloc[lead - 1] == pytest.approx(mean, rel=1e-6)
        law_ref = (
            stats.nbinom(1 / alpha, 1 / (1 + mean * alpha))
            if alpha
            else stats.poisson(mean)
        )
        mask = forecasted.ds == future.ds.iloc[lead - 1]
        np.testing.assert_array_equal(
            forecasted.prediction[mask], law_ref.ppf(levels)
        )


def test_overdispersion_from_training_moments_and_jump_at_zero():
    history, future = _flat_design()
    means = negative_binomial_model(**_LAG)(history, future, freq="D")
    assert means.unique_id.tolist() == future.unique_id.tolist()
    assert means.prediction.tolist() == [2, 2]
    # Variance 4 and mean 2 imply dispersion 1/2 and Pr(count=0)=1/4.
    levels = [0.25, np.nextafter(0.25, 1), 0.5, 0.9]
    model = negative_binomial_quantiles(levels[::-1], **_LAG)
    quantiles = model(history, future, freq="D")
    assert quantiles.prediction.tolist() == [0, 1, 1, 5] * 2


@pytest.mark.parametrize("dispersion", [None, 1e-13, 0])
def test_poisson_limit_for_underdispersion(dispersion):
    model = negative_binomial_quantiles(dispersion=dispersion, **_LAG)
    result = model(*_frame([4] * 6), freq="D")
    assert result.prediction.tolist() == [2, 4, 7]


@pytest.mark.parametrize("dispersion", [0, 0.01, 0.5, 1.0, 100.0])
def test_smallest_count_covering_upper_tail(dispersion):
    means = np.array([0.0, 0.001, 1.0, 100.0, 1e4])
    levels = np.array([0.95, 0.999, 1 - 1e-15])
    values = law.Law(means, dispersion).quantiles(levels)
    reference = (
        stats.nbinom(1 / dispersion, 1 / (1 + dispersion * means[:, None]))
        if dispersion
        else stats.poisson(means[:, None])
    )
    assert (reference.sf(values) <= 1 - levels).all()
    assert (reference.sf(values - 1) > 1 - levels).all()


def test_rare_events_survive_rounding_of_success_probability():
    model = law.Law(np.array([1e-10]), 1e-10)
    assert model.quantiles(np.array([0.5, 1 - 1e-15])).tolist() == [[0, 1]]


@pytest.mark.parametrize("alpha, variance", [(None, 4), (0, 2), (2.0, 10)])
def test_simulations_estimate_conditional_mean_and_variance(alpha, variance):
    history, future = _flat_design()
    model = negative_binomial_samples(
        dispersion=alpha, samples=32000, seed=391, **_LAG
    )
    draws = model(history, future, freq="D")
    pd.testing.assert_frame_equal(draws, model(history, future, freq="D"))
    assert draws.prediction.dtype.kind == "i"
    assert draws.prediction.min() == 0
    assert draws.prediction.mean() == pytest.approx(2, abs=0.05)
    assert draws.prediction.var() == pytest.approx(variance, rel=0.065)


def test_paths_propagate_their_own_shocks():
    history, future = _frame(([0] * 9 + [4] * 9) * 5 + [2], steps=2)
    model = negative_binomial_samples(
        samples=10000, dispersion=0.2, seed=71, penalty=0.5, **_LAG
    )
    paths = model(history, future, freq="D")
    wide = paths.pivot(index="sample", columns="ds", values="prediction")
    assert wide.corr().iloc[0, 1] > 0.25


@pytest.mark.parametrize(
    "factory",
    [
        negative_binomial_model,
        negative_binomial_samples,
        negative_binomial_quantiles,
    ],
)
def test_all_zero_histories_predict_zero(factory):
    result = factory()(*_frame([0] * 50, steps=3), freq="D")
    assert (result.prediction == 0).all()


@pytest.mark.parametrize(
    "factory", [negative_binomial_quantiles, negative_binomial_samples]
)
def test_delayed_targets_and_observed_inputs_stay_hidden(factory):
    dates = pd.date_range("2024-01-01", periods=60)
    first = pd.DataFrame(
        dict(
            unique_id="A",
            ds=dates,
            y=np.arange(60) % 4,
            promo=dates.day % 3,
            visits=dates.day,
            region="east",
            known_at=dates - pd.Timedelta(8, "D"),
            available_at=dates + pd.Timedelta(2, "D"),
        )
    )
    second = first.assign(unique_id="AA", y=0, region="west")
    panel = pd.concat([first, second]).sample(frac=1, random_state=21)
    settings = dict(
        models={"orders": factory()},
        horizon=(1, 3),
        windows=1,
        known=("promo",),
        past=("visits",),
        categorical=("region",),
    )
    original = forecast.probabilistic(panel, **settings)
    assert set(original.horizon) == {1, 3}
    hidden = panel.available_at >= original.origin.min()
    panel.loc[hidden, ["y", "visits"]] = 900
    panel.loc[hidden, "region"] = "new"
    perturbed = forecast.probabilistic(panel, **settings)
    pd.testing.assert_series_equal(original.prediction, perturbed.prediction)


def test_exclude_late_covariates_from_fit():
    history, future = _frame([0, 0, 2, 101, 0])
    history["promo"] = 1
    released = history.ds - pd.Timedelta(5, "D")
    released.iloc[3] = history.ds.iloc[3]
    history.attrs["forecast_known_at"] = released
    model = negative_binomial_model(**_LAG)
    original = model(history, future.assign(promo=1), freq="D")
    history.loc[3, "promo"] = 500
    perturbed = model(history, future.assign(promo=1), freq="D")
    pd.testing.assert_frame_equal(original, perturbed)


@pytest.mark.parametrize(
    "invalid", [True, np.timedelta64(1, "D"), "1", -1, np.nan, 1e9]
)
def test_invalid_options(invalid):
    with pytest.raises(ValueError, match="penalty"):
        negative_binomial_model(penalty=invalid)
    with pytest.raises(ValueError, match="dispersion"):
        negative_binomial_samples(dispersion=invalid)


def test_invalid_counts_and_scaling():
    with pytest.raises(ValueError, match="scale=False"):
        negative_binomial_model(scale=True)
    with pytest.raises(ValueError, match="integer counts"):
        negative_binomial_quantiles(**_LAG)(*_frame([0, 0.5]), freq="D")


def test_reject_invalid_solver_results(monkeypatch):
    failed = types.SimpleNamespace(success=False, message="max iterations")
    monkeypatch.setattr(law.optimize, "minimize", lambda *a, **kw: failed)
    with pytest.raises(ValueError, match="did not converge"):
        negative_binomial_model(**_LAG)(*_flat_design(), freq="D")


def test_overflow_and_invalid_probability_guards(monkeypatch):
    with pytest.raises(ValueError, match="finite predicted rates"):
        scale = law.preprocessing.StandardScaler().fit([[0]])
        law.Fitted(scale, np.array([0, 1]), 0).predict(np.array([[1e6]]))
    with pytest.raises(ValueError, match="quantile exceeds"):
        law.Law(np.array([2.0**52]), 1.0).quantiles(np.array([0.99]))
    monkeypatch.setattr(law.special, "betaincc", lambda *args: np.nan)
    with pytest.raises(ValueError, match="Cannot evaluate"):
        law.Law(np.array([1.0]), 0.5).quantiles(np.array([0.1]))
