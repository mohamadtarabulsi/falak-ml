# SPDX-License-Identifier: SUL-1.0
"""Checks the seasonal effects of Theta at both ends of the history."""

import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _auto_quantiles_recipes
from falak_ml.forecast import _local_recipes

_SHAPE = np.array([1.5, 0.7, 0.4, 1.1, 1.2, 0.9, 1.2])


def _history(count=33, period=7):
    """A growing series with a strong cycle and noise that can be positive."""
    noise = np.random.default_rng(8).normal(size=count)
    season = np.resize(_SHAPE[:period], count)
    return (50 + 0.8 * np.arange(count)) * season + 2 * noise


def _extend(trend, known, dates):
    """Fits a line to known averages and reads it at other dates."""
    design = np.column_stack([known, np.ones(len(known))])
    line = np.linalg.lstsq(design, trend[known], rcond=None)[0]
    for date in dates:
        trend[date] = line[0] * date + line[1]


def _effects(values, period, ratio, ends):
    """Computes the documented seasonal effects one date at a time."""
    count, half = len(values), period // 2
    middle = np.arange(half, count - half)
    trend = np.zeros(count)
    for date in middle:
        cycle = values[date - half : date + half + 1].astype(float)
        if period % 2 == 0:
            cycle[[0, -1]] /= 2
        trend[date] = cycle.sum() / period
    front, back = np.arange(half), np.arange(count - half, count)
    _extend(trend, middle[:period], front)
    _extend(trend, middle[-period:], back)
    if ratio:
        # Positive values average at least one value divided by the period.
        trend = np.maximum(trend, values / period)
    gaps = values / trend if ratio else values - trend
    size = np.abs(gaps - 1 if ratio else gaps)
    weights = np.ones(count)
    for dates in (front, back):
        share = min(1, size[middle].mean() / size[dates].mean()) ** 4
        weights[dates] = share if ends else 0
    result = [
        np.average(gaps[start::period], weights=weights[start::period])
        for start in range(period)
    ]
    return result / np.mean(result) if ratio else result - np.mean(result)


def _window(values, horizon=5):
    """Returns the inputs of one direct forecast call."""
    dates = pd.date_range("2025-01-01", periods=len(values) + horizon)
    frame = pd.DataFrame({"unique_id": "a", "ds": dates})
    return frame[:-horizon].assign(y=values), frame[-horizon:]


@pytest.mark.parametrize("ends", [True, False])
@pytest.mark.parametrize("kind", ["additive", "multiplicative"])
@pytest.mark.parametrize(
    ("count", "period"), [(4, 2), (6, 3), (8, 4), (14, 7), (33, 7), (43, 4)]
)
def test_effects_match_a_calculation_by_date(count, period, kind, ends):
    values = _history(count, period)
    fit = forecast.fit_theta(
        values,
        period=period,
        model="STM",
        decomposition=kind,
        seasonality=True,
        legacy=not ends,
    )
    ratio = kind == "multiplicative"
    expected = _effects(values, period, ratio, ends)
    np.testing.assert_allclose(fit.seasonal, expected, rtol=1e-9, atol=1e-9)
    assert fit.multiplicative == ratio


def test_short_histories_find_the_season_more_closely():
    """Averages 100 histories of nine quarters around a known season."""
    season = np.array([3.0, -1, -2, 0])
    rng = np.random.default_rng(0)
    errors = {True: [], False: []}
    for _ in range(100):
        values = 50 + rng.normal(size=9).cumsum() + np.resize(season, 9)
        for ends, gaps in errors.items():
            fit = forecast.fit_theta(
                values,
                period=4,
                model="STM",
                decomposition="additive",
                seasonality=True,
                legacy=not ends,
            )
            gaps.append(np.sqrt(np.mean((fit.seasonal - season) ** 2)))
    assert np.mean(errors[False]) == pytest.approx(0.458, abs=5e-4)
    assert np.mean(errors[True]) < 0.41


def test_a_jump_in_the_last_days_adds_no_error():
    """Those days lie far from the line, so they hardly count."""
    season = np.array([4.0, 1, -3, 2, -2, -1, -1])
    values = 60 + np.resize(season, 35)
    values[-3:] += 100
    errors = {}
    for ends in (True, False):
        fit = forecast.fit_theta(
            values,
            period=7,
            decomposition="additive",
            seasonality=True,
            legacy=not ends,
        )
        errors[ends] = np.sqrt(np.mean((fit.seasonal - season) ** 2))
    # With full weight the error doubles from 3.5 to 7.7.
    assert errors[True] < errors[False]


def test_growth_from_almost_nothing_stays_positive():
    """The line through the first cycle falls below zero at the first dates."""
    values = np.geomspace(0.01, 5000, 28) * np.resize(_SHAPE, 28)
    fit = forecast.fit_theta(values, period=7, seasonality=True)
    assert fit.multiplicative
    assert min(fit.seasonal) > 0
    np.testing.assert_allclose(fit.seasonal, _effects(values, 7, True, True))
    result = forecast.four_theta(period=7)(*_window(values), freq="D")
    assert (result.prediction > 0).all()


def test_large_values_without_normalizing():
    """Comparing the ends with the middle does not overflow."""
    values = _history() * 1e200
    settings = dict(period=7, seasonality="additive", alpha=1.0)
    raw = forecast.four_theta(normalize=False, **settings)
    scaled = forecast.four_theta(**settings)
    window = _window(values)
    np.testing.assert_allclose(
        raw(*window, freq="D").prediction, scaled(*window, freq="D").prediction
    )


def _clear_season(period, cycles, seed=0):
    """A slow random walk with a known season, over whole cycles."""
    rng = np.random.default_rng(seed)
    time = np.arange(cycles * period)
    season = 5 * np.sin(2 * np.pi * time / period) + 2 * (time % period == 3)
    return 60 + 0.2 * rng.normal(size=len(time)).cumsum() + season


@pytest.mark.parametrize(
    ("period", "cycles"), [(4, 3), (7, 3), (12, 2), (24, 2), (24, 3)]
)
def test_few_cycles_show_a_clear_season(period, cycles):
    values = _clear_season(period, cycles)
    fit = forecast.fit_theta(values, period=period)
    forced = forecast.fit_theta(values, period=period, seasonality=True)
    assert fit == forced
    assert len(fit.seasonal) == period
    old = forecast.fit_theta(values, period=period, legacy=True)
    assert len(old.seasonal) == 1


def test_changes_are_compared_with_the_documented_bound():
    """Recomputes both rules one lag at a time on random series."""
    rng = np.random.default_rng(5)
    found = []
    for strength in np.repeat([0, 0.5, 1, 2], 40):
        season = np.resize(strength * rng.normal(size=6), 24)
        values = 50 + rng.normal(size=24).cumsum() + 2 * season
        rules = []
        for part in (values, np.diff(values)):
            part = part - part.mean()
            acf = [part[k:] @ part[:-k] / (part @ part) for k in range(1, 7)]
            rules.append(acf)
        bartlett = np.sqrt(1 + 2 * np.sum(np.square(rules[0][:5])))
        limit = 1.6448536 / np.sqrt(24)
        old = rules[0][-1] > limit * bartlett
        new = rules[1][-1] > limit
        found.append((strength > 0, old, new))
        for legacy, expected in ((True, old), (False, old or new)):
            fit = forecast.fit_theta(
                values, period=6, model="STM", legacy=legacy
            )
            assert (len(fit.seasonal) == 6) == expected
    seasonal, old, new = np.transpose(found)
    assert new[~seasonal].mean() < 0.1
    assert new[seasonal].mean() > 2 * old[seasonal].mean()


def test_a_straight_line_has_no_season():
    """Its changes do not vary, so there is nothing to compare."""
    fit = forecast.fit_theta(np.arange(3.0, 27), period=12)
    np.testing.assert_allclose(fit.predict(2), [27, 28], rtol=1e-6)
    assert len(fit.seasonal) == 1


_OLD = {
    "auto_theta": dict(
        period=7, model="STM", decomposition="additive", seasonality=None
    ),
    "four_theta": dict(
        theta=2.0,
        period=7,
        seasonality="multiplicative",
        combination="additive",
        trend="linear",
        normalize=True,
        alpha=None,
    ),
    "select_four_theta": dict(
        thetas=[1.0, 2.0],
        period=7,
        windows=2,
        step=None,
        metric="mae",
        normalize=True,
        alpha=None,
    ),
}


@pytest.mark.parametrize("wrapped", [True, False])
@pytest.mark.parametrize("name", sorted(_OLD))
def test_point_models_saved_by_version_06(name, wrapped):
    """Files without the setting keep forecasting from the middle alone."""
    window = _window(_history())
    factory = getattr(forecast, name)
    recipe = factory(**_OLD[name], legacy=True)
    latest = factory(**_OLD[name])
    saved = dict(name=name, parameters=_OLD[name])
    if wrapped:
        recipe = forecast.local_fallback(recipe, period=7)
        latest = forecast.local_fallback(latest, period=7)
        settings = _local_recipes.encode(recipe)["parameters"]
        saved = dict(
            name="local_fallback", parameters=dict(settings, model=saved)
        )
    loaded = _local_recipes.decode(json.loads(json.dumps(saved)))
    old = loaded(*window, freq="D").prediction
    np.testing.assert_array_equal(old, recipe(*window, freq="D").prediction)
    # Saving again and using today's default both keep their own forecasts.
    again = _local_recipes.decode(_local_recipes.encode(loaded))
    np.testing.assert_array_equal(old, again(*window, freq="D").prediction)
    stored = _local_recipes.decode(_local_recipes.encode(latest))
    new = latest(*window, freq="D").prediction
    np.testing.assert_array_equal(new, stored(*window, freq="D").prediction)
    assert np.abs(new - old).max() > 0.1


@pytest.mark.parametrize("name", ["theta_quantiles", "theta_samples"])
def test_distributions_saved_by_version_06(name):
    window = _window(_history())
    factory = getattr(forecast, name)
    recipe = factory(period=7, model="STM", legacy=True)
    saved = _auto_quantiles_recipes.encode(recipe)
    del saved["parameters"]["legacy"]
    loaded, _ = _auto_quantiles_recipes.decode(saved, (0.5,))
    old = loaded(*window, freq="D").prediction
    np.testing.assert_array_equal(old, recipe(*window, freq="D").prediction)
    new = factory(period=7, model="STM")(*window, freq="D").prediction
    assert np.abs(new - old).max() > 0.1


def test_a_search_pickled_by_version_06():
    """Its state has no such field, so the class supplies the old value."""
    search = forecast.select_four_theta(period=7, windows=2)
    assert not search.legacy
    vars(search).pop("legacy")
    history, future = _window(_history())
    pd.testing.assert_frame_equal(
        search(history, future, freq="D"),
        forecast.select_four_theta(period=7, windows=2, legacy=True)(
            history, future, freq="D"
        ),
    )


@pytest.mark.parametrize(
    "factory",
    [
        forecast.auto_theta,
        forecast.four_theta,
        forecast.select_four_theta,
        forecast.theta_quantiles,
        forecast.theta_samples,
    ],
)
def test_legacy_must_be_a_bool(factory):
    with pytest.raises(ValueError, match="legacy must be a bool"):
        factory(period=7, legacy="no")
