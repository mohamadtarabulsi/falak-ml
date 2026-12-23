# SPDX-License-Identifier: SUL-1.0
"""Checks MFLES components, inner validation and outer publication cutoffs."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _local_recipes
from falak_ml.forecast import panel
from falak_ml.forecast import runner
from falak_ml.forecast.mfles import auto_mfles
from falak_ml.forecast.mfles import mfles

_MEDIAN = {"trend_rate": [0], "level_rate": [0], "exogenous_rate": [0]}


def _sample(values, horizon=3):
    """Returns a released series and its matching future calendar."""
    dates = pd.date_range("2024-01-01", periods=len(values) + horizon)
    rows = pd.DataFrame({"unique_id": "x", "ds": dates})
    return rows.iloc[:-horizon].assign(y=values), rows.iloc[-horizon:].copy()


@pytest.mark.parametrize("logged", [False, True])
def test_one_break_trend_on_both_scales(logged):
    """One exact hinge at t=12 must extrapolate the second slope."""
    time = np.arange(27)
    values = 2 + 0.1 * time - 0.3 * np.maximum(0, time - 12)
    if logged:
        values = np.exp(values)
    model = mfles(
        rounds=1,
        trend_rate=1,
        changepoints=1,
        multiplicative=logged,
        level_rate=0,
    )
    result = model(*_sample(values[:-3]), freq="D")
    np.testing.assert_allclose(result.prediction, values[-3:], atol=1e-12)


def test_multiseasonal_reconstruction():
    """Two passes recover orthogonal cycles, including a Nyquist cosine."""
    time = np.arange(56 + 13)
    values = (
        10
        + (-1.0) ** time
        + np.sin(2 * np.pi * time / 4)
        + 2 * np.cos(6 * np.pi * time / 7)
    )
    model = mfles((4, 7), rounds=2, seasonal_rate=1, trend_rate=0, level_rate=0)
    result = model(*_sample(values[:56], horizon=13), freq="D")
    np.testing.assert_allclose(result.prediction, values[56:])


@pytest.mark.parametrize(("period", "last"), [(9, 4), (24, 10), (80, 15)])
def test_harmonics_follow_the_period(period, last):
    """Without an order the last harmonic depends on the cycle length."""
    time = np.arange(3 * period + 5)
    angles = 2 * np.pi * time / period
    options = {"rounds": 1, "seasonal_rate": 1, "trend_rate": 0}
    model = mfles((period,), fourier_order=None, level_rate=0, **options)
    values = np.cos(last * angles) + 7
    result = model(*_sample(values[:-5], 5), freq="D")
    np.testing.assert_allclose(result.prediction, values[-5:])
    if 2 * last < period - 2:
        values = np.cos((last + 1) * angles) + 7
        result = model(*_sample(values[:-5], 5), freq="D")
        np.testing.assert_allclose(result.prediction, 7, atol=1e-9)


def test_break_needs_enough_values_on_each_side():
    """A new slope of the last 12 days is a break or not, by the setting."""
    time = np.arange(43)
    values = 5 + 0.2 * time + 1.0 * np.maximum(0, time - 28)
    data = _sample(values[:40])
    options = {"changepoints": 40, "level_rate": 0, "trend_rate": 1}
    short = mfles(segment=12, **options)
    result = short(*data, freq="D").prediction
    np.testing.assert_allclose(result, values[40:], atol=0.05)
    long = mfles(segment=21, **options)
    line = np.polyval(np.polyfit(time[:40], values[:40], 1), time[40:])
    np.testing.assert_allclose(long(*data, freq="D").prediction, line)
    assert _local_recipes.decode(_local_recipes.encode(short)) == short


@pytest.mark.parametrize(
    ("periods", "count", "logged", "still"),
    [((), 5, 0, 0), ((7,), 6, 3, 0), ((24, 168), 8, 4, 2)],
)
def test_settings_compared_by_default(periods, count, logged, still):
    """Growth in percent needs a season, and a fixed level several seasons."""
    grid = auto_mfles(periods).grid
    assert len(set(grid)) == len(grid) == count
    assert sum(settings.multiplicative for settings in grid) == logged
    assert sum(settings.level_rate == 0 for settings in grid) == still
    breaks = [settings.segment for settings in grid if settings.changepoints]
    assert breaks == ([] if periods else [50])


def test_level_waits_until_all_cycles_are_fitted():
    """A level that moves in the first pass follows the cycle of the third."""
    time = np.arange(4 * 60 + 30)
    values = (
        50
        + 3 * np.sin(2 * np.pi * time / 6)
        + 20 * np.sin(2 * np.pi * time / 60)
    )
    history = _sample(values[:-30], 30)
    options = {"rounds": 3, "trend_rate": 0, "seasonal_rate": 1, "alpha": 0.7}
    early = mfles((4, 6, 60), **options)(*history, freq="D")
    late = mfles((4, 6, 60), level_after=1, **options)(*history, freq="D")
    np.testing.assert_allclose(late.prediction, values[-30:], atol=0.01)
    assert abs(early.prediction - values[-30:]).max() > 1


def test_search_finds_daily_and_weekly_cycles():
    """Hourly demand with quiet weekends and a level that moves slowly."""
    time = np.arange(24 * 7 * 5)
    day = 2 * np.pi * time / 24
    level = 100 + 12 * np.sin(day) + 5 * np.cos(4 * day) + 3 * np.sin(6 * day)
    level -= 8 * np.isin(time // 24 % 7, [5, 6])
    level += 6 * np.sin(2 * np.pi * time / 1100)
    values = level + np.random.default_rng(0).normal(size=len(time))
    data = _sample(values[:-48], 48)
    model = auto_mfles((24, 168))
    error = model(*data, freq="D").prediction - level[-48:]
    assert np.mean(np.abs(error)) < 2
    scores = model.selection(*data, freq="D")
    assert scores.loc[scores.selected, "alpha"].item() == 2 / 25


def test_equal_covariates_share_one_effect():
    """Two copies of a promotion have no unique solution, but one forecast."""
    promo = np.arange(23) % 4
    history, future = _sample(5 + 2.0 * promo[:20])
    model = mfles(rounds=1, trend_rate=0, level_rate=0, exogenous_rate=1)
    for name in ("promo", "again"):
        history[name] = promo[:20]
        future[name] = promo[20:]
    result = model(history, future, freq="D")
    np.testing.assert_allclose(result.prediction, 5 + 2.0 * promo[20:])


def test_older_saved_search_keeps_its_candidates():
    """A file without a config entry forecasts with the first six settings."""
    options = {"periods": [7], "test_size": None, "windows": 2, "step": None}
    old = {"name": "auto_mfles", "parameters": {**options, "metric": "smape"}}
    time = np.arange(40)
    values = 20 + 0.2 * time + 3 * np.sin(2 * np.pi * time / 7)
    values += 2 * (time % 9 == 4)
    data = _sample(values)
    model = _local_recipes.decode(old)
    assert _local_recipes.encode(model) == old
    # Forecasts of the first six settings for the same history.
    expected = [24.952812353670826, 26.139614090993895, 28.23878590168779]
    np.testing.assert_allclose(model(*data, freq="D").prediction, expected)
    new = auto_mfles((7,))
    assert _local_recipes.decode(_local_recipes.encode(new)) == new
    assert abs(new(*data, freq="D").prediction - expected).max() > 0.1


@pytest.mark.parametrize("wait", [0, 3])
def test_level_updates_include_the_last_observation(wait):
    """Four updates toward level 2 from 0 with alpha=1/2 yield 1.875.

    Passes that leave the level alone don't use up the round that moves it.
    """
    options = {"rounds": 1, "trend_rate": 0, "level_rate": 1, "alpha": 0.5}
    model = mfles(level_after=wait, **options)
    result = model(*_sample([0] * 8 + [2] * 4), freq="D")
    np.testing.assert_allclose(result.prediction, 1.875)


def test_known_covariate_and_unseen_change():
    """An input held constant in training cannot explain future shifts."""
    signal = np.arange(18) % 5
    history, future = _sample(7 + 3 * signal[:15])
    history["promo"] = signal[:15]
    future["promo"] = signal[15:]
    history["ignored"] = 5
    future["ignored"] = 1000
    model = mfles(rounds=1, trend_rate=0, level_rate=0, exogenous_rate=1)
    result = model(history, future, freq="D")
    np.testing.assert_allclose(result.prediction, 7 + 3 * signal[15:])
    history["promo"] = 1
    prediction = model(history, future, freq="D").prediction
    np.testing.assert_allclose(prediction, history.y.median())


def test_robust_fit_reduces_outlier_influence():
    """An isolated bad reading near the end otherwise lifts the fitted trend."""
    values = np.arange(40)
    values[-2] = 1000
    options = {"rounds": 1, "trend_rate": 1, "changepoints": 0, "level_rate": 0}
    normal = mfles(**options)(*_sample(values), freq="D")
    robust = mfles(robust=True, **options)(*_sample(values), freq="D")
    assert normal.prediction.iloc[0] > 100
    assert abs(robust.prediction.iloc[0] - 40) < 3


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        ("mae", 6),
        ("mse", 36.25),
        ("rmse", np.sqrt(36.25)),
        ("mape", (5.5 / 11 + 6.5 / 12) / 2),
        ("smape", 5.5 / 16.5 + 6.5 / 17.5),
    ],
)
def test_metrics_in_original_units(metric, expected):
    """A median of 5.5 predicts targets 11 and 12."""
    model = auto_mfles(test_size=2, windows=1, metric=metric, config=_MEDIAN)
    scores = model.selection(*_sample(np.arange(1, 13)), freq="D")
    assert scores.score.item() == pytest.approx(expected)


def test_different_winners_tie_order_and_permuted_rows():
    """The first candidate wins a tie, the line wins on a trend."""
    series = [_sample(np.arange(20)), _sample(np.ones(20))]
    history, future = [
        pd.concat([a, b.assign(unique_id="b")]).sample(frac=1, random_state=5)
        for a, b in zip(*series)
    ]
    model = auto_mfles(
        test_size=4,
        windows=3,
        step=2,
        metric="mae",
        config={
            **_MEDIAN,
            "trend_rate": [0, 1],
            "rounds": [1],
            "changepoints": [0],
        },
    )
    scores = model.selection(history, future, freq="D")
    winners = scores[scores.selected].set_index("unique_id")
    assert winners.trend_rate.to_dict() == {"b": 0, "x": 1}
    np.testing.assert_allclose(winners.score, 0, atol=1e-12)
    result = model(history, future, freq="D")
    assert result.ds.tolist() == future.ds.tolist()
    expected = np.where(
        future.unique_id == "b", 1, (future.ds - history.ds.min()).dt.days
    )
    np.testing.assert_allclose(result.prediction, expected)


def test_inner_cutoff_excludes_late_and_subsequent_targets():
    """A release exactly at validation start truncates the entire prefix."""
    history, _ = _sample(np.arange(12))
    history["available_at"] = history.ds
    history.loc[8, "available_at"] = history.ds.iloc[10]
    model = auto_mfles(windows=1, metric="mae", config=_MEDIAN)
    for late in [4, 1000]:
        history.loc[8:9, "y"] = late
        prepared = panel.prepare(history)
        window = prepared.window(prepared.next_date, 2, include_releases=True)
        scores = model.selection(*window, freq="D")
        assert scores.score.item() == pytest.approx(10.5 - 3.5)
    history.loc[1, "available_at"] = history.ds.iloc[10]
    prepared = panel.prepare(history)
    window = prepared.window(prepared.next_date, 2, include_releases=True)
    with pytest.raises(ValueError, match="Too few released"):
        model(*window, freq="D")


def test_outer_bridge_does_not_enlarge_inner_horizon():
    """A two-step bridge leaves ten released values and two scored dates."""
    history, _ = _sample(np.arange(12))
    history["available_at"] = pd.date_range("2024-01-03", periods=12)
    prepared = panel.prepare(history)
    window = prepared.window(prepared.next_date, 2, include_releases=True)
    model = auto_mfles(windows=1, metric="mae", config=_MEDIAN)
    assert len(window[1]) == 4
    scores = model.selection(*window, freq="D")
    assert scores.score.item() == pytest.approx(8.5 - 2.5)
    result = runner.predict(history, {"median": model}, horizon=2)
    np.testing.assert_allclose(result.prediction, 4.5)


def test_inner_covariate_publication_time():
    """A known input at the outer origin can be unavailable in validation."""
    history, future = _sample(np.arange(12))
    data = pd.concat([history, future]).reset_index(drop=True)
    data["promo"] = np.arange(len(data))
    data["known_at"] = data.ds.min()
    data.loc[10, "known_at"] = data.ds.iloc[9]
    model = auto_mfles(
        windows=1, config={"trend_rate": [0], "exogenous_rate": [1]}
    )
    prepared = panel.prepare(data, known=["promo"])
    window = prepared.window(prepared.next_date, 3, include_releases=True)
    with pytest.raises(ValueError, match="Covariate unavailable"):
        model(*window, freq="D")
    with pytest.raises(ValueError, match="known_at metadata"):
        model(*prepared.window(prepared.next_date, 3), freq="D")
    data["known_at"] = data.ds.min()
    output = runner.predict(data, {"tuned": model}, known=["promo"], horizon=3)
    np.testing.assert_allclose(output.prediction, [12, 13, 14])


def test_default_candidates_log_eligibility_and_zero_denominators():
    """Positive histories add log candidates and all-zero sMAPE is zero."""
    model = auto_mfles((7,))
    result = model.selection(*_sample(np.arange(1, 25)), freq="D")
    assert result.multiplicative.sum() == 3
    assert result.selected.sum() == 1
    zero = model.selection(*_sample(np.zeros(24)), freq="D")
    assert len(zero) == 3
    assert zero.score.eq(0).all()


@pytest.mark.parametrize(
    "settings",
    [
        {"periods": 1},
        {"periods": [1]},
        {"periods": [3, 3]},
        {"rounds": 0},
        {"fourier_order": 1.5},
        {"changepoints": -1},
        {"changepoints": True},
        {"level_after": -1},
        {"segment": 0},
        {"level_after": 1.0},
        {"robust": 0},
        {"alpha": 0},
        {"trend_rate": 1.1},
        {"seasonal_rate": np.nan},
    ],
)
def test_reject_bad_settings(settings):
    with pytest.raises(ValueError):
        mfles(**settings)


@pytest.mark.parametrize(
    "settings",
    [
        {"test_size": 0},
        {"windows": False},
        {"metric": "median"},
        {"step": -2},
        {"config": {}},
        {"config": {"unseen": [1]}},
        {"config": {"alpha": []}},
        {"config": {"rounds": 1}},
    ],
)
def test_reject_bad_search(settings):
    with pytest.raises(ValueError):
        auto_mfles(**settings)


def test_reject_infeasible_search_and_model():
    """Invalid searches and missing timestamps fail before ranking outputs."""
    data = _sample(np.zeros(12))
    with pytest.raises(ValueError, match="positive"):
        mfles(multiplicative=True)(*data, freq="D")
    with pytest.raises(ValueError, match="positive"):
        auto_mfles(config={"multiplicative": [True]})(*data, freq="D")
    with pytest.raises(ValueError, match="MAPE"):
        auto_mfles(metric="mape")(*data, freq="D")
    with pytest.raises(ValueError, match="Insufficient"):
        auto_mfles(windows=3)(*data, freq="D")
    with pytest.raises(ValueError, match="at least four"):
        mfles()(*_sample(np.zeros(3)), freq="D")
    with pytest.raises(ValueError, match="auto_mfles"):
        mfles().selection(*data, freq="D")
    data[0].attrs["forecast_releases"] = (pd.NaT,)
    with pytest.raises(ValueError, match="misaligned"):
        auto_mfles()(*data, freq="D")
    series = _sample(np.exp(np.linspace(1.0, 690.0, 8)))
    with pytest.raises(ValueError, match="numeric range"):
        mfles(multiplicative=True, trend_rate=1)(*series, freq="D")


def test_large_finite_errors_and_overflow():
    """A finite symmetric score survives a nonrepresentable difference."""
    data = _sample([1e308] * 10 + [-1e308] * 2)
    model = auto_mfles(test_size=2, windows=1, config=_MEDIAN)
    assert model.selection(*data, freq="D").score.item() == 2
    model = auto_mfles(test_size=2, windows=1, metric="mse", config=_MEDIAN)
    with pytest.raises(ValueError, match="score exceeds numeric range"):
        model.selection(*data, freq="D")
    model = auto_mfles(test_size=2, windows=1, metric="rmse", config=_MEDIAN)
    data = _sample([1e308] * 10 + [0.0] * 2)
    assert model.selection(*data, freq="D").score.item() == 1e308
