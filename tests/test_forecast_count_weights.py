# SPDX-License-Identifier: SUL-1.0
"""Training weights in the Poisson, hurdle and negative binomial models."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model
from sklearn import tree

from falak_ml import forecast
from falak_ml.forecast import _count_recipes
from falak_ml.forecast import _hurdle_law
from falak_ml.forecast import _nb_regression
from falak_ml.forecast import _pooled

_NAMES = ("poisson", "hurdle", "negative_binomial")


def _nothing(values):
    """Leaves the target history out of the design."""
    return np.zeros(len(values))


def _plain():
    """Builds unpenalized models of an intercept and the known inputs."""
    options = dict(
        lags=(), windows=(), ewm=(), transforms={1: _nothing}, calendar=False
    )
    rate = linear_model.PoissonRegressor(alpha=0, max_iter=2000, tol=1e-10)
    chance = linear_model.LogisticRegression(max_iter=2000, tol=1e-10)
    return {
        "poisson": forecast.poisson_model(rate, **options),
        "hurdle": forecast.hurdle_model(
            size=rate, occurrence=chance, **options
        ),
        "negative_binomial": forecast.negative_binomial_model(
            penalty=0, **options
        ),
    }


def _sales(days=80, stores=("east", "west"), seed=3):
    """Draws daily counts with a planned event and an importance column."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=days)
    parts = []
    for name in stores:
        event = (rng.random(days) < 0.4).astype(float)
        mean = 1 + 3 * event
        parts.append(
            pd.DataFrame(
                dict(
                    unique_id=name,
                    ds=dates,
                    y=rng.negative_binomial(2, 2 / (2 + mean)).astype(float),
                    event=event,
                    known_at=dates - pd.Timedelta(30, "D"),
                    cost=rng.choice([0.0, 0.5, 1.0, 4.0], days),
                )
            )
        )
    return pd.concat(parts, ignore_index=True)


def _future(predictor):
    """Plans an event on the first of the two dates."""
    rows = predictor.make_future_dataframe()
    first = rows["ds"].eq(rows["ds"].min())
    return rows.assign(event=first.astype(float), known_at="2025-01-01")


@pytest.mark.parametrize("name", _NAMES)
def test_means_match_weighted_groups(name):
    """An event indicator alone reproduces each group's weighted mean."""
    data = _sales()
    # Large weights outvote the fixed penalty of the logistic regression.
    data["cost"] *= 1e7
    predictor = forecast.Predictor(2, known=["event"], sample_weight="cost")
    predictor.fit_single(data, _plain()[name])
    result = predictor.predict(_future(predictor))
    for lead in (1, 2):
        # One row of features and the lead come before the first target.
        used = data[data.groupby("unique_id").cumcount() >= lead]
        rows = used[used["event"] == (lead == 1)]
        expected = (rows["cost"] * rows["y"]).sum() / rows["cost"].sum()
        found = result.loc[result["horizon"] == lead, "prediction"]
        np.testing.assert_allclose(found, expected, rtol=1e-4)
        assert abs(expected / rows["y"].mean() - 1) > 0.01


def _batch(weights, rows=None):
    """Makes one lead's examples, or a selection that repeats some rows."""
    rng = np.random.default_rng(8)
    design = np.column_stack((rng.normal(size=(60, 2)), np.full(60, 0.1)))
    targets = rng.negative_binomial(1.2, 0.25, 60).astype(float)
    if rows is not None:
        design, targets = design[rows], targets[rows]
    return _pooled.Batch(design.copy(), targets, [], weights)


def _laws():
    """Returns fitting functions with estimated dispersion."""
    chance = linear_model.LogisticRegression(max_iter=2000, tol=1e-10)
    rate = linear_model.PoissonRegressor(max_iter=2000, tol=1e-10)
    hurdle = forecast.hurdle_quantiles(size=rate, occurrence=chance).train
    return {
        "hurdle": hurdle,
        "negative_binomial": forecast.negative_binomial_model().train,
    }


def _compare(left, right, rtol=1e-5):
    """Checks that two fits give the same distributions."""
    design = _batch(None).design
    np.testing.assert_allclose(left.dispersion, right.dispersion, rtol=rtol)
    np.testing.assert_allclose(
        left.predict(design).mean, right.predict(design).mean, rtol=rtol
    )


@pytest.mark.parametrize("name", ("hurdle", "negative_binomial"))
def test_whole_weights_repeat_rows(name):
    """A row of weight three counts as three rows and zero removes a row."""
    train = _laws()[name]
    weights = np.arange(60) % 4
    repeated = np.repeat(np.arange(60), weights)
    weighted = train(_batch(weights.astype(float)))
    _compare(weighted, train(_batch(None, repeated)))
    assert weighted.dispersion > 0.05
    plain = train(_batch(None))
    assert abs(weighted.dispersion / plain.dispersion - 1) > 0.01


@pytest.mark.parametrize("name", ("hurdle", "negative_binomial"))
def test_zero_weight_removes_the_row(name):
    """An impossible count with weight zero leaves the fit unchanged."""
    train = _laws()[name]
    weights = np.where(np.arange(60) < 20, 0.0, 1.0)
    batch = _batch(weights)
    batch.targets[:20] = 1e6
    batch.design[:20] = 1e3
    _compare(train(batch), train(_batch(None, slice(20, None))), rtol=1e-9)


def test_dispersion_matches_moments():
    """A loop over rows gives the same variance beyond Poisson."""
    weights = np.random.default_rng(1).exponential(size=60) * 1e4
    batch = _batch(weights)
    pilot = _nb_regression.fit(batch, dispersion=0.0, penalty=0.01)
    mean = pilot.predict(batch.design).mean
    above = below = 0.0
    for weight, count, rate in zip(weights, batch.targets, mean, strict=True):
        above += weight * ((count - rate) ** 2 - rate)
        below += weight * rate**2
    fitted = _nb_regression.fit(batch, dispersion=None, penalty=0.01)
    np.testing.assert_allclose(fitted.dispersion, above / below)
    rescaled = _nb_regression.fit(
        _batch(weights / 1e9), dispersion=None, penalty=0.01
    )
    _compare(fitted, rescaled, rtol=1e-6)


def test_hurdle_dispersion_matches_moments():
    """Only the sizes of weighted sales enter the excess variance."""
    train = _laws()["hurdle"]
    weights = np.random.default_rng(1).exponential(size=60)
    batch = _batch(weights)
    fitted = train(batch)
    law = fitted.predict(batch.design)
    above = below = sold = 0.0
    for weight, count, rate in zip(
        weights, batch.targets, law.excess, strict=True
    ):
        if count:
            sold += weight
            above += weight * ((count - 1 - rate) ** 2 - rate)
            below += weight * rate**2
    np.testing.assert_allclose(fitted.dispersion, above / below)
    np.testing.assert_allclose(fitted.prevalence, sold / weights.sum())
    assert isinstance(fitted, _hurdle_law.Fitted)


@pytest.mark.parametrize("name", _NAMES)
def test_save_update_and_refit(name, tmp_path):
    """A reopened predictor keeps each row's weight in whatever order."""
    data = _sales()
    mixed = data.sample(frac=1, random_state=4)
    cut = mixed["ds"] < "2025-03-15"
    models = {"counts": forecast.model(name)}
    options = dict(known=["event"], sample_weight="cost")
    predictor = forecast.Predictor(2, **options).fit(
        mixed[cut], models, windows=2
    )
    path = tmp_path / "counts"
    predictor.save(path, data_only=True)
    restored = forecast.Predictor.load(path)
    future = _future(predictor)
    before = predictor.predict(future, model="counts")
    pd.testing.assert_frame_equal(
        restored.predict(future, model="counts"), before
    )
    restored.update(mixed[~cut], refit=True)
    fresh = forecast.Predictor(2, **options).fit_single(data, models["counts"])
    future = _future(fresh)
    found = restored.predict(future, model="counts")["prediction"]
    expected = fresh.predict(future)["prediction"]
    np.testing.assert_allclose(found, expected)
    even = forecast.Predictor(2, **options).fit_single(
        data.assign(cost=1.0), models["counts"]
    )
    assert not np.allclose(even.predict(future)["prediction"], expected)
    with pytest.raises(ValueError, match="sample_weight"):
        later = mixed[~cut].drop(columns="cost")
        predictor.update(later)


@pytest.mark.parametrize("name", _NAMES)
def test_later_weights_do_not_reach_earlier_forecasts(name):
    """Validation at each origin sees the weights released before it."""
    data = _sales()
    models = {"counts": forecast.model(name)}
    late = data.copy()
    last = late["ds"] >= late["ds"].max() - pd.Timedelta(1, "D")
    late.loc[last, "cost"] = 50.0
    rows = [
        forecast.Predictor(2, known=["event"], sample_weight="cost")
        .fit(frame, models, windows=3)
        .validation_predictions()
        for frame in (data, late)
    ]
    pd.testing.assert_frame_equal(*rows)
    early = data.copy()
    early.loc[early["ds"] < "2025-02-01", "cost"] = 50.0
    changed = (
        forecast.Predictor(2, known=["event"], sample_weight="cost")
        .fit(early, models, windows=3)
        .validation_predictions()
    )
    assert not np.allclose(changed["prediction"], rows[0]["prediction"])


@pytest.mark.parametrize("name", _NAMES)
def test_a_late_store_forecasts_like_one_with_unweighted_rows(name):
    """Days before a store opened are worth the same absent or at weight 0."""
    data = _sales()
    recipe = forecast.model(name, lags=(1, 2), windows=(3,), ewm=())
    opened = pd.Timestamp("2025-01-20")
    late = data["unique_id"].eq("east") & data["ds"].lt(opened)
    # The first three days have no complete lag window of their own.
    early = data["ds"].lt(opened + pd.Timedelta(3, "D"))
    early &= data["unique_id"].eq("east")
    padded = data.assign(
        y=data["y"].where(~late, 0.0), cost=data["cost"].where(~early, 0.0)
    )
    found = []
    for rows in (padded, padded[~late]):
        predictor = forecast.Predictor(1, known=["event"], sample_weight="cost")
        predictor.fit(rows, {"counts": recipe}, windows=2)
        found += [
            predictor.predict(_future(predictor), model="counts"),
            predictor.validation_predictions(),
        ]
    for expected, actual in zip(found[:2], found[2:], strict=True):
        columns = ["unique_id", "ds", "prediction"]
        pd.testing.assert_frame_equal(actual[columns], expected[columns])


def test_known_inputs_can_have_any_name():
    """The column that holds the weights never replaces an input."""
    data = _sales()
    late = data["unique_id"].eq("east") & data["ds"].lt("2025-01-20")
    found = []
    for name in ("event", "forecast_weights"):
        rows = data[~late].rename(columns={"event": name})
        predictor = forecast.Predictor(2, known=[name], sample_weight="cost")
        predictor.fit_single(rows, _plain()["poisson"])
        future = _future(predictor)
        future[name] = future["event"]
        found.append(predictor.predict(future)["prediction"])
    np.testing.assert_array_equal(found[1], found[0])


def test_unweighted_dates_must_leave_examples():
    """A model never trains on nothing without saying so."""
    data = _sales().assign(cost=0.0)
    predictor = forecast.Predictor(2, known=["event"], sample_weight="cost")
    for name in _NAMES:
        with pytest.raises(ValueError, match="No positive sample_weight"):
            predictor.fit_single(data, forecast.model(name)).predict(
                _future(forecast.Predictor(2).fit_single(data, _plain()[name]))
            )


class _Unweighted(linear_model.PoissonRegressor):
    """A regressor whose fit has no sample_weight."""

    def fit(self, X, y):  # pylint: disable=arguments-differ
        """Hides the inherited weights."""
        return super().fit(X, y)


def test_estimators_must_accept_weights():
    """The error names the model instead of dropping its weights."""
    data = _sales()
    recipes = {
        "rate": forecast.poisson_model(_Unweighted()),
        "size": forecast.hurdle_model(size=_Unweighted()),
    }
    for name, recipe in recipes.items():
        assert not _count_recipes.supports_weight(recipe)
        predictor = forecast.Predictor(2, sample_weight="cost")
        with pytest.raises(ValueError, match=f"sample_weight.*{name}"):
            predictor.fit(data, {name: recipe}, windows=2)
    assert forecast.model_capabilities("hurdle").sample_weight
    trees = forecast.hurdle_model(
        occurrence=tree.DecisionTreeClassifier(max_depth=2, random_state=0)
    )
    assert _count_recipes.supports_weight(trees)
