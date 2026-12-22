# SPDX-License-Identifier: SUL-1.0
"""Tests that a wrapped regression is trained once inside a predictor."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler

from falak_ml import forecast

_LAST = pd.Timestamp("2025-05-20")


def _sales(ids: int = 3, uneven: bool = False) -> pd.DataFrame:
    """Simulates growing weekly demand with a price known in advance."""
    rng = np.random.default_rng(3)
    frames = []
    for number in range(ids):
        dates = pd.date_range("2025-01-01", periods=168)[20 * number * uneven :]
        day = np.arange(len(dates))
        price = rng.normal(size=len(day))
        level = (30 + 10 * number) * (1 + day / 200)
        season = 5 * np.sin(2 * np.pi * day / 7)
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": f"store-{number}",
                    "ds": dates,
                    "y": level + season + 2 * price + rng.normal(size=len(day)),
                    "price": price,
                    "known_at": dates - pd.Timedelta(30, "D"),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _month_end(date) -> bool:
    return date.days_in_month - date.day < 3


_FITS = []


class _Counted(Ridge):
    """Notes every call of fit."""

    def fit(self, X, y, sample_weight=None):
        _FITS.append(len(X))
        return super().fit(X, y, sample_weight)


_DATES = forecast.SequentialEncoder(
    cyclic=("weekday",), position=True, custom={"month_end": _month_end}
)
_PLAIN = forecast.regression(_Counted(), calendar=False)
_DIRECT = forecast.regression(_Counted(), strategy="direct", calendar=False)
_DATED = {
    "dates": _PLAIN,
    "direct dates": _DIRECT,
    "both": forecast.transform(_DIRECT, differences=(7,)),
}
_RECIPES = {
    **{name: _DATES.wrap(recipe) for name, recipe in _DATED.items()},
    "differences": forecast.transform(_PLAIN, differences=(7,), log1p=True),
    "steps": forecast.transform(_PLAIN, steps=[1, RobustScaler()]),
}


def _refitted(name: str):
    """Hides a recipe in a function, which trains at every prediction."""
    recipe = _RECIPES[name]

    def forecaster(history, future, *, freq):
        return recipe(history, future, freq=freq)

    return forecaster


@pytest.mark.parametrize("known", ((), ("price",)))
@pytest.mark.parametrize("name", _RECIPES)
def test_first_forecasts_match_a_model_trained_on_the_spot(name, known):
    frame = _sales()
    train, later = frame[frame["ds"] <= _LAST], frame[frame["ds"] > _LAST]
    future = later.groupby("unique_id").head(7).drop(columns="y")
    future = future if known else None
    results = [
        forecast.Predictor(7, known=known)
        .fit_single(train, recipe)
        .predict(future)
        for recipe in (_RECIPES[name], _refitted(name))
    ]
    pd.testing.assert_frame_equal(*results, rtol=1e-11)


@pytest.mark.parametrize("name", _RECIPES)
def test_series_may_start_on_different_dates(name):
    frame = _sales(uneven=True)
    train = frame[frame["ds"] <= _LAST].drop(columns=["price", "known_at"])
    predictor = forecast.Predictor(7).fit_single(train, _RECIPES[name])
    # The same steps by hand, with the date features as known inputs.
    recipe, future, options = _RECIPES[name], None, {}
    if name in _DATED:
        dates = _DATES.fit(train)
        train = dates.transform(train, past=True)
        train["known_at"] = train["ds"].min()
        future = dates.future(predictor.make_future_dataframe())
        recipe, options = _DATED[name], {"known": dates.columns}
    fitted = forecast.fit_regression(train, recipe, horizon=7, **options)
    np.testing.assert_allclose(
        predictor.predict()["prediction"],
        fitted.predict(future=future)["prediction"],
        rtol=1e-12,
    )


@pytest.mark.parametrize("name", _RECIPES)
def test_new_rows_change_the_lags_and_not_the_coefficients(name):
    frame = _sales()
    train = frame[frame["ds"] <= _LAST]
    week = frame[frame["ds"].between("2025-05-21", "2025-05-27")]
    predictor = forecast.Predictor(7).fit_single(train, _RECIPES[name])
    _FITS.clear()
    before = predictor.predict()
    predictor.update(week)
    after = predictor.predict()
    assert not _FITS
    assert after["origin"].unique() == pd.Timestamp("2025-05-28")
    # Lags reach only seven days back, so older rows don't matter.
    replaced = forecast.Predictor(7).fit_single(train, _RECIPES[name])
    replaced.update(week.assign(y=week["y"] + 5))
    moved = replaced.predict()["prediction"] - after["prediction"]
    assert (moved.abs() > 0.1).all()
    predictor.refit_full()
    trained = forecast.Predictor(7).fit_single(
        frame[frame["ds"] <= "2025-05-27"], _RECIPES[name]
    )
    pd.testing.assert_frame_equal(predictor.predict(), trained.predict())
    assert not after["prediction"].equals(trained.predict()["prediction"])
    assert len(before) == len(after) == 21


@pytest.mark.parametrize("outside", (True, False))
def test_date_features_belong_outside_target_transforms(outside):
    """The other order works too, but trains at every prediction."""
    inner = _DATES.wrap(_PLAIN)
    recipe = forecast.transform(inner, differences=(7,))
    if outside:
        recipe = _RECIPES["both"]
    predictor = forecast.Predictor(7).fit_single(_sales(), recipe)
    _FITS.clear()
    assert predictor.predict()["prediction"].notna().all()
    assert bool(_FITS) != outside


def test_updates_match_a_directly_fitted_regression():
    frame = _sales()
    train = frame[frame["ds"] <= _LAST]
    week = frame[frame["ds"].between("2025-05-21", "2025-05-27")]
    recipe = _RECIPES["differences"]
    predictor = forecast.Predictor(7).fit_single(train, recipe).update(week)
    fitted = forecast.fit_regression(train, recipe, horizon=7).update(week)
    np.testing.assert_allclose(
        predictor.predict()["prediction"],
        fitted.predict()["prediction"],
        rtol=1e-12,
    )


@pytest.mark.parametrize("name", ("dates", "both"))
def test_new_series_and_a_saved_file(name, tmp_path):
    frame = _sales(ids=4)
    new = frame["unique_id"] == "store-3"
    past = frame["ds"] <= _LAST
    predictor = forecast.Predictor(7).fit_single(
        frame[past & ~new], _RECIPES[name]
    )
    _FITS.clear()
    predictor.save(tmp_path / "model.falak")
    restored = forecast.Predictor.load(tmp_path / "model.falak", trusted=True)
    pd.testing.assert_frame_equal(restored.predict(), predictor.predict())
    moved = restored.transfer(frame[past & new])
    moved.update(frame[~past & new])
    scored = restored.panel_predictions(frame, windows=2, models="model")
    assert set(scored["unique_id"]) == set(frame["unique_id"])
    assert scored["origin"].nunique() == 2
    error = (scored["prediction"] - scored["actual"]).abs().mean()
    guess = (scored["reference"] - scored["actual"]).abs().mean()
    assert error < guess
    assert moved.predict()["unique_id"].unique() == ["store-3"]
    assert not _FITS


def test_scaled_copies_of_inputs_are_kept_too():
    recipe = dataclasses.replace(_DIRECT, scale_inputs=("price",))
    wrapped = _DATES.wrap(recipe)
    frame = _sales()
    # Prices differ by store, so that a scaled copy changes the forecast.
    frame["price"] *= frame["unique_id"].map(
        {"store-0": 1, "store-1": 5, "store-2": 25}
    )
    train, later = frame[frame["ds"] <= _LAST], frame[frame["ds"] > _LAST]
    future = later.groupby("unique_id").head(7).drop(columns="y")
    predictors = {
        name: forecast.Predictor(7, known=("price",)).fit_single(train, model)
        for name, model in {
            "kept": wrapped,
            "on the spot": lambda *rows, freq: wrapped(*rows, freq=freq),
            "plain": _DATES.wrap(_DIRECT),
        }.items()
    }
    kept, spot, plain = (
        item.predict(future)["prediction"] for item in predictors.values()
    )
    np.testing.assert_allclose(kept, spot, rtol=1e-11)
    assert (kept - plain).abs().max() > 0.01
    _FITS.clear()
    predictors["kept"].update(later.groupby("unique_id").head(7))
    following = later.groupby("unique_id").head(14).groupby("unique_id").tail(7)
    predictors["kept"].predict(following.drop(columns="y"))
    assert not _FITS
