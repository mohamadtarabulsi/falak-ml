# SPDX-License-Identifier: SUL-1.0
"""Tests conditional sale frequency, sizes and feedback on sparse demand."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn import dummy
from sklearn import tree

from falak_ml import forecast
from falak_ml.forecast.hurdle import (
    hurdle_model,
    hurdle_quantiles,
    hurdle_samples,
)

_LAG = dict(lags=(1,), windows=(), ewm=(), calendar=False)
_PRIOR = dict(
    occurrence=dummy.DummyClassifier(strategy="prior"),
    size=dummy.DummyRegressor(),
    **_LAG,
)


def _frame(counts, steps=1):
    dates = pd.date_range("2024-01-01", periods=len(counts) + steps)
    history = pd.DataFrame(dict(unique_id="A", ds=dates[:-steps], y=counts))
    future = pd.DataFrame(dict(unique_id="A", ds=dates[-steps:]))
    return history, future


def test_direct_mean_and_quantiles_against_known_mixture():
    history, future = _frame([0] + [0, 0, 1, 5] * 9)
    # Half of eligible labels are sales, with excess mean 2 and variance 4.
    mean = hurdle_model(**_PRIOR)(history, future, freq="D")
    assert mean.prediction.item() == pytest.approx(1.5)
    levels = np.array([0.05, 0.5, 0.501, 0.7, 0.9, 0.95, 0.999])
    for dispersion in [None, 0, 1e-12, 0.5, 2.0]:
        model = hurdle_quantiles(levels[::-1], dispersion=dispersion, **_PRIOR)
        table = model(history, future, freq="D")
        conditional = 2 * levels[2:] - 1
        if dispersion == 2.0:
            extra = stats.nbinom.ppf(conditional, 0.5, 0.2)
        elif dispersion in (None, 0.5):
            extra = stats.nbinom.ppf(conditional, 2, 0.5)
        else:
            extra = stats.poisson.ppf(conditional, 2)
        np.testing.assert_array_equal(table["quantile"], levels)
        np.testing.assert_array_equal(table.prediction, [0, 0, *(1 + extra)])


def test_leads_trained_separately_with_shuffled_panel():
    first, future = _frame([0, 0, 0, 2, 4], 2)
    history = pd.concat([first, first.assign(unique_id="AB", y=0)])
    future = pd.concat([future, future.assign(unique_id="AB")])
    future = future.sample(frac=1, random_state=5)
    result = hurdle_model(**_PRIOR)(history, future, freq="D")
    pd.testing.assert_frame_equal(
        result[["unique_id", "ds"]], future.reset_index(drop=True)
    )
    # One item has no sales. Both borrow the pooled estimate at each lead.
    expected = np.where(result.ds == result.ds.min(), 6 / 8, 6 / 6)
    np.testing.assert_allclose(result.prediction, expected)


@pytest.mark.parametrize("dispersion,variance", [(None, 4.25), (0, 3.25)])
def test_one_step_draws_recover_mixture_moments(dispersion, variance):
    history, future = _frame([0] + [0, 0, 1, 5] * 12)
    sample = hurdle_samples(
        samples=40000, dispersion=dispersion, seed=31, **_PRIOR
    )
    first = sample(history, future, freq="D")
    pd.testing.assert_frame_equal(first, sample(history, future, freq="D"))
    assert first.prediction.dtype.kind in "iu"
    assert (first.prediction == 0).mean() == pytest.approx(0.5, abs=0.01)
    assert first.prediction.mean() == pytest.approx(1.5, abs=0.035)
    assert first.prediction.var() == pytest.approx(variance, abs=0.15)


def test_each_path_feeds_its_own_draw_into_next_lag():
    history, future = _frame([0, 1] * 8 + [0, 0], 7)
    model = hurdle_samples(
        occurrence=tree.DecisionTreeClassifier(random_state=10),
        samples=256,
        seed=12,
        **_LAG,
    )
    table = model(history, future[::-1], freq="D")
    paths = table.pivot(index="sample", columns="ds", values="prediction")
    assert set(paths.iloc[:, 0]) == {0, 1}
    # Sale after a sale is impossible here. After a zero it is likely.
    assert (paths.diff(axis=1).abs().sum(axis=1) > 0).all()
    assert (paths.to_numpy()[:, 1:] * paths.to_numpy()[:, :-1] == 0).all()


@pytest.mark.parametrize("units", [0, 1])
@pytest.mark.parametrize(
    "factory", [hurdle_model, hurdle_quantiles, hurdle_samples]
)
def test_degenerate_outcomes(factory, units):
    history, future = _frame([units] * 30, 4)
    table = factory()(history, future, freq="D")
    assert (table.prediction == units).all()


def test_feature_release_excludes_ineligible_sale_from_both_fits():
    history, future = _frame([0, 0, 2, 101, 0])
    history["promo"] = 1
    released = history.ds - pd.Timedelta(5, "D")
    released.iloc[3] = history.ds.iloc[3]
    history.attrs["forecast_known_at"] = released
    point = hurdle_model(**_PRIOR)(history, future.assign(promo=1), freq="D")
    assert point.prediction.item() == pytest.approx(2 / 3)


@pytest.mark.parametrize("factory", [hurdle_quantiles, hurdle_samples])
def test_unpublished_targets_and_features_do_not_change_predictions(factory):
    dates = pd.date_range("2024-01-01", periods=56)
    first = pd.DataFrame(
        dict(
            unique_id="A",
            ds=dates,
            y=np.where(dates.day % 5 == 0, dates.day, 0),
            promo=(dates.day % 5 == 0).astype(int),
            visits=dates.day,
            segment="town",
            stores=4,
            known_at=dates - pd.Timedelta(7, "D"),
            available_at=dates + pd.Timedelta(2, "D"),
        )
    )
    second = first.assign(unique_id="AB", y=0, segment="city", stores=9)
    panel = pd.concat([first, second]).sample(frac=1, random_state=12)
    options = dict(
        models={"demand": factory()},
        horizon=(1, 3),
        windows=1,
        known=("promo",),
        past=("visits",),
        static=("stores",),
        categorical=("segment",),
    )
    original = forecast.probabilistic(panel, **options)
    assert set(original.horizon) == {1, 3}
    hidden = panel.available_at >= original.origin.min()
    panel.loc[hidden, ["y", "visits", "stores"]] = 777
    panel.loc[hidden, "segment"] = "new"
    altered = forecast.probabilistic(panel, **options)
    pd.testing.assert_series_equal(original.prediction, altered.prediction)


@pytest.mark.filterwarnings("ignore::falak_ml.forecast.LeakageWarning")
def test_promotion_lift_and_calibrated_lead_time_totals():
    rng = np.random.default_rng(29)
    promo = rng.integers(0, 2, size=120)
    history, future = _frame(promo * 4, 2)
    sales = pd.concat(
        [history.assign(promo=promo), future.assign(promo=[0, 1])]
    )
    sales["known_at"] = sales.ds - pd.Timedelta(14, "D")
    result = forecast.run(
        sales,
        {"demand": hurdle_model(**_LAG)},
        known=("promo",),
        horizon=2,
        windows=5,
        step=2,
        ensemble=False,
        select=False,
        level=None,
    )
    assert result.future.prediction.iloc[1] > 3.5
    assert result.future.prediction.iloc[0] < 0.5
    error = result.backtest.prediction - result.backtest.actual
    assert error.abs().mean() < 0.25
    paths = forecast.probabilistic(
        sales,
        {"demand": hurdle_samples(**_LAG)},
        known=("promo",),
        horizon=2,
        windows=12,
        step=2,
    )
    orders = forecast.lead_time_orders(paths, calibration=paths, level=0.8)
    assert orders.n_calibration.max() == 11
    assert orders.covered.mean() >= 0.75


@pytest.mark.parametrize("invalid", [True, -1, np.inf, np.nan, 1e9, "2"])
def test_reject_bad_dispersion(invalid):
    with pytest.raises(ValueError, match="dispersion"):
        hurdle_samples(dispersion=invalid)


def test_reject_unusable_models_and_data():
    with pytest.raises(ValueError, match="classifier"):
        hurdle_model(occurrence=dummy.DummyRegressor())
    with pytest.raises(ValueError, match="quantiles"):
        hurdle_quantiles(None)
    with pytest.raises(ValueError, match="seed"):
        hurdle_samples(seed=-1)
    with pytest.raises(ValueError, match="two samples"):
        hurdle_samples(samples=1)
    model = hurdle_model(**_LAG)
    history, future = _frame([1, 2], 2)
    with pytest.raises(ValueError, match="at least 3"):
        model(history, future, freq="D")
    with pytest.raises(ValueError, match="regular time grid"):
        model(history, future.assign(unique_id="unknown"), freq="D")
    with pytest.raises(ValueError, match="integer counts"):
        model(history.assign(y=0.5), future, freq="D")


def test_reject_malformed_probability_law(monkeypatch):
    history, future = _frame([0, 1, 0, 3])
    model = hurdle_quantiles(**_PRIOR)
    with monkeypatch.context() as patch:
        patch.setattr(
            dummy.DummyClassifier,
            "predict_proba",
            lambda *args: np.array([[0.8, 0.9]]),
        )
        with pytest.raises(ValueError, match="sale probabilities"):
            model(history, future, freq="D")
    monkeypatch.setattr(stats.poisson, "isf", lambda *args: np.inf)
    with pytest.raises(ValueError, match="Forecast counts"):
        model(history, future, freq="D")


def test_zero_estimated_mean_uses_point_mass_at_one_for_positive_sales():
    history, future = _frame([0, 4, 3])
    fixed = dummy.DummyRegressor(strategy="constant", constant=0)
    result = hurdle_quantiles(size=fixed, **_LAG)(history, future, freq="D")
    assert (result.prediction == 1).all()


def test_exact_zero_mass_boundary_and_reversed_classes(monkeypatch):
    history, future = _frame([0, 0, 1, 1, 1, 1])
    model = hurdle_quantiles([0.2, 0.201], **_PRIOR)
    np.testing.assert_array_equal(
        model(history, future, freq="D").prediction, [0, 1]
    )
    original = dummy.DummyClassifier.fit

    def reversed_fit(self, *args):
        original(self, *args)
        self.classes_ = self.classes_[::-1]
        self.class_prior_ = self.class_prior_[::-1]
        return self

    monkeypatch.setattr(dummy.DummyClassifier, "fit", reversed_fit)
    np.testing.assert_array_equal(
        model(history, future, freq="D").prediction, [0, 1]
    )


def test_reject_extreme_estimated_dispersion():
    history, future = _frame([0, 4, 3])
    tiny = dummy.DummyRegressor(strategy="constant", constant=1e-10)
    with pytest.raises(ValueError, match="Estimated dispersion"):
        hurdle_quantiles(size=tiny, **_LAG)(history, future, freq="D")
