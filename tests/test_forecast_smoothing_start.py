# SPDX-License-Identifier: SUL-1.0
"""Tests how ETS models start, compare their errors and open older files."""

# pylint: disable=protected-access

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _innovations
from falak_ml.forecast import _local_distributions
from falak_ml.forecast import _local_recipes
from falak_ml.forecast import smoothing

_SALES = [12.0, 7, 9, 15, 13, 8, 10, 17, 15, 9, 11, 19, 16, 10, 13, 21]


def _table(values):
    """Makes one daily series."""
    days = pd.date_range("2024-01-01", periods=len(values))
    return pd.DataFrame({"ds": days, "y": values})


def _future(model, values, horizon=4):
    """Returns the forecasts that follow one series."""
    rows = forecast.predict(_table(values), {"x": model}, horizon=horizon)
    return rows["prediction"].to_numpy()


@pytest.mark.parametrize("period", [4, 7])
@pytest.mark.parametrize("season", ["A", "M"])
def test_seasons_match_reference(period, season):
    """The first seasons agree with a classical decomposition."""
    seasonal = pytest.importorskip("statsmodels.tsa.seasonal")
    values = np.random.default_rng(period).uniform(1, 9, 3 * period + 2)
    reference = seasonal.seasonal_decompose(
        values,
        model="additive" if season == "A" else "multiplicative",
        period=period,
    )
    _, _, factors = _innovations.average_start(
        values.tolist(), period, "N", season
    )
    np.testing.assert_allclose(factors, reference.seasonal[:period])


def test_start_recovers_planted_states():
    """A line plus a cycle has known states before the first observation."""
    time = np.arange(1, 15)
    cycle = np.array([3.0, -1.0, 0.0, -2.0])
    values = 5 + 0.3 * time + cycle[(time - 1) % 4]
    level, slope, factors = _innovations.average_start(
        values.tolist(), 4, "A", "A"
    )
    np.testing.assert_allclose([level, slope], [5, 0.3])
    np.testing.assert_allclose(factors, cycle, atol=1e-12)
    assert _innovations.average_start([7.0], 1, "A", "N") == (7.0, 0.0, [0.0])


@pytest.mark.parametrize(
    ("later", "flatter"),
    [(0.5, "last"), (2.0, "first"), (-3.0, None)],
)
def test_trend_starts_with_the_flattest_line(later, flatter):
    """The first ten, the last ten and all values must agree on a trend."""
    time = np.arange(1, 31)
    values = 100 + time + (later - 1) * np.maximum(time - 10, 0)
    values = values + np.random.default_rng(0).normal(0, 0.1, 30)
    lines = {
        "first": np.polyfit(time[:10], values[:10], 1)[0],
        "all": np.polyfit(time, values, 1)[0],
        "last": np.polyfit(time[-10:], values[-10:], 1)[0],
        None: 0.0,
    }
    assert flatter is None or abs(lines[flatter]) == min(
        abs(lines[name]) for name in ("first", "all", "last")
    )
    slope = lines[flatter]
    # Every line starts from the middle of the first ten values.
    level = values[:10].mean() - 5.5 * slope
    for trend, expected in (("A", slope), ("M", 1 + slope / level)):
        start = _innovations.average_start(values.tolist(), 1, trend, "N")
        np.testing.assert_allclose(start[:2], [level, expected], atol=1e-9)
        assert start[2] == [0.0]


def test_trend_needs_a_cycle_to_adapt():
    """The trend rate is a share of one season, checked by hand."""
    rollout = _innovations.ets_candidate("AAN", 2, False)[0]
    loss, _, points = rollout(
        [2, 4, 7], [0.5, 0.5], 2, start=lambda *_: (2.0, 0.0, [0.0])
    )
    # Levels 2, 3, 5.125 and slopes 0, 0.25, 0.71875.
    assert loss == 4 + 3.75**2
    assert points == [5.84375, 6.5625]


@pytest.mark.parametrize("seed", [0, 1])
def test_odd_first_day(seed):
    """One wrong hour on the first day must not reach the forecast."""
    rng = np.random.default_rng(seed)
    hours = np.arange(24 * 12)
    clean = 100 + 30 * np.sin(2 * np.pi * hours / 24)
    values = (clean + rng.normal(0, 1, hours.size))[:-24]
    values[5] += 200
    result = _future(forecast.auto_ets(period=24), values, 24)
    assert np.abs(result - clean[-24:]).max() < 5


def test_morning_rise_is_no_trend():
    """Without a season the forecast stays in the range of an hourly cycle."""
    hours = np.arange(24 * 20)
    noise = np.random.default_rng(0).normal(0, 1, hours.size)
    values = 100 + 30 * np.sin(2 * np.pi * hours / 24) + noise
    result = _future(forecast.ets(), values, 48)
    assert values.min() < result.min() and result.max() < values.max()


def _model(size, loss, adjustment):
    """Makes a model with fixed errors that forecasts its own loss."""

    def rollout(values, params, horizon, skip):
        """Ignores the observations and coefficients."""
        del values, params, skip
        return loss, adjustment, [loss] * horizon

    return rollout, [0.5] * size, [(0, 1)] * size


@pytest.mark.parametrize(
    ("models", "expected"),
    [
        # Ten errors with a spread of 0.3 reach below zero, 0.2 do not.
        ([(1, 0.9, -50.0), (1, 0.5, 0.0)], 0.5),
        ([(1, 0.5, 0.0), (1, 0.4, -50.0)], 0.4),
        ([(1, 0.9, -50.0)], 0.9),
        # Additive errors have no such limit.
        ([(1, 0.9, 0.0), (3, 0.6, 0.0)], 0.9),
    ],
)
def test_wide_relative_errors_come_last(models, expected):
    """Relative errors above the limit only win without another model."""
    candidates = [_model(*model) for model in models]
    _, _, future = smoothing._search([1.0] * 11, 2, candidates, 1, 0.25)
    assert future == [expected] * 2


def _selected(values, period):
    """Lets an additive and a relative error compete for one cycle ahead."""
    candidates = [
        _innovations.ets_candidate(code, period, False)
        for code in ("ANA", "MNM")
    ]
    return smoothing._fit(values, period, candidates, period, average=True)


@pytest.mark.parametrize("seed", [0, 2])
def test_noisy_nights_keep_the_days(seed):
    """Sales near zero at night must not decide the forecast of the day."""
    rng = np.random.default_rng(seed)
    hours = np.arange(24 * 12)
    day = (hours % 24 >= 7) & (hours % 24 < 21)
    noise = np.zeros(hours.size)
    for hour in range(1, hours.size):
        shock = rng.normal(0, 0.06 if day[hour] else 0.48)
        noise[hour] = 0.8 * noise[hour - 1] + shock
    level = np.where(day, 1000.0, 30.0)
    values = level * np.exp(noise)
    result = _selected(values, 24)
    assert np.abs(result / level[:24] - 1)[day[:24]].max() < 0.1
    # The relative error scores better, but its forecast is far too high or low.
    # It stays available by name.
    relative = _future(forecast.ets("MNM", period=24), values, 24)
    assert np.abs(relative / level[:24] - 1)[day[:24]].max() > 0.6


def test_small_relative_errors_still_win():
    """Noise in proportion to the season selects a relative error."""
    rng = np.random.default_rng(0)
    values = np.tile([10.0, 60, 100, 30], 30) * rng.normal(1, 0.1, 120)
    expected = _future(forecast.ets("MNM", period=4), values)
    np.testing.assert_array_equal(_selected(values, 4), expected)


@pytest.mark.parametrize("code", ["MNA", "MAA"])
def test_half_the_level_still_fits(code):
    """A season that was larger than the new level needs slow rates at first."""
    rng = np.random.default_rng(0)
    cycle = np.array([2.0, 60, 100, 38])
    values = np.tile(cycle, 10) * rng.normal(1, 0.02, 40)
    values[20:] /= 2
    with pytest.raises(ValueError, match="No valid smoothing model"):
        _future(forecast.ets(code, period=4, legacy=True), values)
    result = _future(forecast.ets(code, period=4), values)
    np.testing.assert_allclose(result, cycle / 2, rtol=0.05)


def test_slower_rates_stay_in_bounds():
    """The last attempt changes as little as the bounds allow."""
    candidate = _innovations.ets_candidate("MAA", 4, True)
    rates = [rates for _, rates, _ in smoothing._slower([candidate])]
    np.testing.assert_allclose(rates[0], [0.4, 0.1, 0.1, 0.94])
    np.testing.assert_allclose(rates[-1], [0.0001, 0.0001, 0.0001, 0.8])
    assert (np.diff(rates, axis=0) <= 0).all()


def test_long_history_widens_the_first_line():
    """The first fifth of 100 values counts, not only the first ten."""
    values = np.r_[np.zeros(10), np.arange(1.0, 91)]
    _, slope, _ = _innovations.average_start(values.tolist(), 1, "A", "N")
    assert slope == pytest.approx(np.polyfit(np.arange(20), values[:20], 1)[0])


def test_costs_of_averages_and_trends():
    """Averaged seasons count as estimates, and a fast trend costs more."""
    params = np.array([0.4, 0.5, 0.1])
    costs = {
        code: _innovations.ets_candidate(code, 4, False)[3](params, 50)
        for code in ("ANN", "AAN", "ANA", "AAA")
    }
    assert costs == {"ANN": 0, "AAN": 4, "ANA": 6, "AAA": 10}


@pytest.mark.parametrize("seed", range(1, 6))
def test_last_jump_is_no_trend(seed):
    """Two fast years after 18 with a growth of one don't last forever."""
    noise = np.random.default_rng(seed).normal(0, 0.5, 20)
    values = 100 + np.arange(20) + noise
    values[-2:] += [2, 5]
    growth = {}
    for legacy in (False, True):
        result = _future(forecast.ets(legacy=legacy), values, 6)
        growth[legacy] = (result[-1] - values[-1]) / 6
    assert growth[False] == pytest.approx(1, abs=0.2)
    assert growth[True] > 2.4


def test_weekday_noise_is_no_season():
    """Averages over four noisy weeks aren't a weekly pattern."""
    chosen = []
    for seed in range(20):
        values = np.random.default_rng(seed).normal(100, 5, 28)
        chosen.append(np.ptp(_future(forecast.auto_ets(period=7), values, 7)))
    assert sum(width < 0.5 for width in chosen) >= 15


def _filter(values, state, first, second):
    """Applies the published equations of one complex state to each value."""
    level, potential = state
    for value in values:
        error = value - level
        level, potential = (
            level - (1 - second) * potential + (first - second) * error,
            level + (1 - first) * potential + (first + second) * error,
        )
    return level, potential


def test_complex_state_starts_from_both_ends():
    """One pass to the end and one back give the states before the start."""
    values = [3.0, 4.0, 6.0, 5.0, 8.0]
    first, second = 1.2, 0.9
    rollout = _innovations.complex_candidate("none", 1)[0]
    start = lambda *_: (3.0, 0.0, [0.0])  # pylint: disable=C3001
    _, _, points = rollout(values, [first, second], 1, start=start)
    state = _filter(values, (3.0, 3.0 / first), first, second)
    state = _filter(values[::-1], state, first, second)
    state = _filter(values, state, first, second)
    assert points == pytest.approx([state[0]])


def test_costs_of_complex_models():
    """Drift costs more in a long history, and no state may last forever."""
    costs = {
        kind: _innovations.complex_candidate(kind, 7)[3]
        for kind in ("none", "simple", "partial", "full")
    }
    steady, drifting = [1.3, 1.0, 1.3, 1.0], [1.3, 0.9, 1.3, 1.0]
    for kind, seasons in (("none", 0), ("simple", 12), ("partial", 12)):
        assert costs[kind](steady, 100) == seasons
        assert costs[kind](drifting, 100) == pytest.approx(seasons + 20)
    assert costs["full"](steady, 100) == 12
    # Errors of a pure level with a rate of 2.5 grow by half at each step.
    assert costs["none"]([2.5, 1.0], 100) == np.inf
    assert costs["full"]([1.3, 1.0, 2.5, 1.0], 100) == np.inf
    assert costs["partial"]([1.3, 1.0, 2.5], 100) == 12


@pytest.mark.parametrize("seed", range(3))
def test_complex_cycle_does_not_drift(seed):
    """Five days ahead, hourly forecasts stay near the known daily cycle."""
    hours = np.arange(24 * 25)
    clean = 100 + 30 * np.sin(2 * np.pi * hours / 24)
    noise = np.random.default_rng(seed).normal(0, 3, hours.size)
    values = (clean + noise)[: 24 * 20]
    result = _future(forecast.auto_ces(period=24), values, 120)
    assert np.abs(result - clean[24 * 20 :]).max() < 6


def test_steep_start_still_fits():
    """A line that starts below zero is no first level for growth in percent."""
    values = np.r_[np.ones(8), 50.0 * np.arange(1, 23)]
    level, _, _ = _innovations.average_start(values.tolist(), 1, "M", "N")
    assert level < 0
    result = _future(forecast.ets("AMN"), values)
    before = _future(forecast.ets("AMN", legacy=True), values)
    # The search ends at slightly different values on a Mac.
    np.testing.assert_allclose(result, before, rtol=1e-2)


# Forecasts of version 0.7.0 for the four days after _SALES.
_SAVED = [
    (
        {
            "name": "ets",
            "parameters": {"code": "AAA", "period": 4, "damped": False},
        },
        [17.475388, 11.755614, 15.05037, 22.623544],
    ),
    (
        {"name": "auto_ets", "parameters": {"period": 4}},
        [17.055871, 11.054896, 13.99063, 21.119963],
    ),
    (
        {"name": "auto_ces", "parameters": {"period": 4}},
        [18.395435, 11.15446, 13.939889, 23.574196],
    ),
]


@pytest.mark.parametrize(("saved", "expected"), _SAVED)
def test_old_files_forecast_the_same(saved, expected):
    """A model saved by 0.7.0 still starts from the first cycle."""
    wrapped = {
        "name": "local_fallback",
        "parameters": {
            "model": saved,
            "period": 4,
            "min_history": 8,
            "constant": False,
        },
    }
    for descriptor in (saved, wrapped):
        recipe = _local_recipes.decode(descriptor)
        np.testing.assert_allclose(_future(recipe, _SALES), expected, rtol=1e-4)
        again = _local_recipes.encode(recipe)
        assert _local_recipes.encode(_local_recipes.decode(again)) == again


def test_old_paths_are_the_same():
    """Quantiles saved by 0.7.0 keep the states of the first cycle."""
    options = {
        "code": "AAA",
        "period": 4,
        "damped": False,
        "num_samples": 20,
        "quantiles": [0.5],
        "seed": 0,
        "method": "bootstrap",
    }
    model, _ = _local_distributions.decode(
        {
            "kind": "local_distribution",
            "name": "ets_samples",
            "parameters": options,
        },
        [0.5],
    )
    rows = forecast.probabilistic(_table(_SALES), {"x": model}, horizon=4)
    np.testing.assert_allclose(
        rows["prediction"],
        [17.927658, 12.106723, 15.553334, 23.245778],
        rtol=1e-4,
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_saving_keeps_the_choice(legacy):
    """New files say how the states start."""
    for model in (
        forecast.ets("AAA", period=4, legacy=legacy),
        forecast.auto_ets(period=4, legacy=legacy),
        forecast.auto_ces(period=4, legacy=legacy),
    ):
        saved = _local_recipes.encode(model)
        assert saved["parameters"]["legacy"] is legacy
        np.testing.assert_array_equal(
            _future(_local_recipes.decode(saved), _SALES),
            _future(model, _SALES),
        )
