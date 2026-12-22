# SPDX-License-Identifier: SUL-1.0
"""Numerical and release-boundary tests for statistical forecasts."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _local_minimum
from falak_ml.forecast import _local_recipes
from falak_ml.forecast import baselines
from falak_ml.forecast import predictor as predictors
from falak_ml.forecast import runner
from falak_ml.forecast import statistical


def _predict(
    method: str, values: list[float], horizon: int, **options: object
) -> np.ndarray:
    """Runs a model on a regular grid including unobserved future dates."""
    frame = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2001-01-01", periods=len(values) + horizon),
        }
    )
    history = frame.iloc[:-horizon].assign(y=values)
    model = statistical.statistical_model(method, **options)
    return model(history, frame.iloc[-horizon:], freq="D")[
        "prediction"
    ].to_numpy()


@pytest.mark.parametrize(
    ("method", "options", "values", "expected"),
    [
        ("mean", {}, [1, 2, 8], [11 / 3, 11 / 3]),
        ("drift", {}, [1, -20, 7], [10, 13]),
        ("moving_average", {"window": 2}, [1, 4, 12], [8, 10, 9, 9.5]),
        ("ewma", {"alpha": 0.5}, [1, 2, 9], [5.25, 5.25]),
        ("linear_trend", {}, [2, 5, 3], [13 / 3, 29 / 6]),
        (
            "holt",
            {"alpha": 0.5, "beta": 0.25},
            [1, 3, 7],
            [8.25, 10.5, 12.75],
        ),
        (
            "damped_holt",
            {"alpha": 0.5, "beta": 0.25, "damping": 0.5},
            [1, 3, 7],
            [6.1875, 6.53125, 6.703125],
        ),
        (
            "holt_winters",
            {"period": 2, "alpha": 0.5, "beta": 0.25, "gamma": 0.5},
            [2, 6, 4, 8, 10],
            [12.5, 12, 15.5],
        ),
        ("theta", {"alpha": 0.5}, [0, 6, 0], [1.5, 1.5]),
        ("theta", {"alpha": 1}, [1, 2, 3], [3.5, 4]),
        (
            "seasonal_mean",
            {"period": 3},
            [1, 6, 10, 3, 8, 14, 5],
            [7, 12, 3, 7, 12],
        ),
    ],
)
def test_hand_calculated(
    method: str,
    options: dict,
    values: list[float],
    expected: list[float],
) -> None:
    """Checks levels, trends and seasonal updates on short examples."""
    actual = _predict(method, values, len(expected), **options)
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("method", statistical.METHODS)
def test_series_fit_independently(method: str) -> None:
    """Shuffled panel rows, duplicate index labels and different scales."""
    frame = pd.MultiIndex.from_product(
        [["a", "b", "c"], pd.date_range("2001-01-01", periods=24, freq="MS")],
        names=["unique_id", "ds"],
    ).to_frame(index=False)
    constants = {"a": 0.0, "b": -1e-22, "c": 1e308}
    frame["temperature"] = np.arange(len(frame))
    frame.index = [0] * len(frame)
    frame = frame.sample(frac=1.0, random_state=11)
    mask = frame["ds"] < "2002-05-01"
    history = frame[mask].copy()
    history["y"] = history["unique_id"].map(constants)
    future = frame[~mask]
    model = statistical.statistical_model(method)
    output = model(history, future, freq="MS")
    pd.testing.assert_frame_equal(
        output[["unique_id", "ds"]],
        future[["unique_id", "ds"]].reset_index(drop=True),
    )
    np.testing.assert_allclose(
        output["prediction"],
        0.0 if method == "zero" else future["unique_id"].map(constants),
    )


@pytest.mark.parametrize("method", ["holt_winters", "seasonal_trend"])
@pytest.mark.parametrize("length", [6, 7, 11, 20])
def test_additive_trend_with_partial_cycles(method: str, length: int) -> None:
    days = np.arange(length + 9)
    series = 5 - 2 * days + np.take([5, -9, 4], days % 3)
    actual = _predict(method, series[:length], 9, period=3)
    np.testing.assert_allclose(actual, series[length:], atol=1e-12)


def test_seasonal_least_squares() -> None:
    """Matches a regression on time and one binary column per season."""
    values = np.random.default_rng(55).normal(size=53)
    time = np.arange(65)
    design = np.column_stack([time, np.eye(7)[time % 7]])
    coefficients = np.linalg.lstsq(design[:53], values, rcond=None)[0]
    actual = _predict("seasonal_trend", values, 12)
    np.testing.assert_allclose(actual, design[53:] @ coefficients)


@pytest.mark.parametrize("size", [9, 10])
def test_fft_selects_dominant_cycle(size: int) -> None:
    time = np.arange(3 * size + 1)
    base = 10 + 2 * np.sin(2 * np.pi * time / size)
    observed = base + 0.1 * np.cos(4 * np.pi * time / size)
    actual = _predict("fft", observed[:size], len(time) - size, harmonics=1)
    np.testing.assert_allclose(actual, base[size:])


def test_fft_accounts_for_nyquist_energy() -> None:
    """An alternating signal contributes its energy in a single bin."""
    time = np.arange(10)
    alternating = 0.8 * (-1.0) ** time
    observed = alternating + np.cos(2 * np.pi * time / 10)
    actual = _predict("fft", observed, 10, harmonics=1)
    np.testing.assert_allclose(actual, alternating)


def test_fft_extends_trend() -> None:
    actual = _predict("fft", [1, 3, 5, 7, 9], 3, detrend=True)
    np.testing.assert_allclose(actual, [11, 13, 15])


@pytest.mark.parametrize("method", statistical.METHODS)
def test_forecast_bridges_unreleased_target(method: str) -> None:
    """The initial unscored predictions span the full reporting delay."""
    dates = pd.date_range("2020-03-01", periods=20)
    released = list(range(1, 19))
    frame = pd.DataFrame(
        {"ds": dates, "y": released + [-9999, 9999], "available_at": dates}
    )
    frame.loc[18, "available_at"] = dates[-1] + pd.Timedelta(1, "D")
    predictions = runner.predict(
        frame, {"test": statistical.statistical_model(method)}, horizon=3
    )
    expected = _predict(method, released, 5)[2:]
    np.testing.assert_allclose(predictions["prediction"], expected)


@pytest.mark.parametrize(
    ("method", "required"),
    [
        ("drift", 2),
        ("moving_average", 7),
        ("linear_trend", 2),
        ("holt", 2),
        ("damped_holt", 2),
        ("holt_winters", 14),
        ("seasonal_mean", 7),
        ("seasonal_trend", 14),
        ("fft", 2),
    ],
)
def test_short_history(method: str, required: int) -> None:
    with pytest.raises(ValueError, match=f"{required} released"):
        _predict(method, [1] * (required - 1), 1)


@pytest.mark.parametrize(
    ("method", "options"),
    [
        ("ewma", {"alpha": False}),
        ("ewma", {"alpha": "0.4"}),
        ("ewma", {"alpha": np.nan}),
        ("holt", {"beta": 1.01}),
        ("holt_winters", {"gamma": 0}),
        ("damped_holt", {"damping": -0.01}),
        ("moving_average", {"window": 1.5}),
        ("seasonal_mean", {"period": True}),
        ("seasonal_trend", {"period": 0}),
        ("fft", {"harmonics": -1}),
    ],
)
def test_invalid_parameters(method: str, options: dict) -> None:
    with pytest.raises(ValueError, match=next(iter(options))):
        statistical.statistical_model(method, **options)


def test_method_and_option_names() -> None:
    with pytest.raises(ValueError, match="Unknown"):
        statistical.statistical_model("average")
    with pytest.raises(TypeError, match="period"):
        statistical.statistical_model("mean", period=3)
    with pytest.raises(TypeError, match="detrend"):
        statistical.statistical_model("fft", detrend=1)


def test_unrepresentable_forecast() -> None:
    with pytest.raises(ValueError, match="nonfinite"):
        _predict("drift", [-1e308, 1e308], 1)


def _prices(changes: float, seed: int = 7) -> np.ndarray:
    """Simulates prices in cents that move on the given share of days."""
    rng = np.random.default_rng(seed)
    steps = rng.uniform(-0.2, 0.2, 300) * (rng.random(300) < changes)
    return np.round(5000 * np.exp(steps.cumsum())) / 100


@pytest.mark.parametrize(
    ("method", "options"), [("naive", {}), ("moving_average", {"window": 1})]
)
def test_last_value_repeats_exactly(method: str, options: dict) -> None:
    """Counts a roundoff in the repeated value as a predicted move."""
    prices = _prices(1.0)
    for stop in range(200, 300):
        actual = _predict(method, prices[:stop], 3, **options)
        assert actual.tolist() == [prices[stop - 1]] * 3


def test_averages_of_equal_values_are_exact() -> None:
    """Keeps a flat window or weekday at its value beside other levels."""
    rng = np.random.default_rng(3)
    for level in np.round(rng.uniform(1, 200, 100), 2):
        recent = [level / 3, 250.01] + [level] * 7
        assert _predict("moving_average", recent, 9).tolist() == [level] * 9
        week = [level, level, 2 * level, 0.1 * level] * 5 + [level]
        actual = _predict("seasonal_mean", week, 4, period=4)
        assert actual.tolist() == [week[i % 4] for i in range(21, 25)]


@pytest.mark.parametrize("method", sorted({*statistical.METHODS} - {"zero"}))
def test_constant_series_stay_at_their_value(method: str) -> None:
    for level in (19.99, 0.1, -7.77, 1234.56, 5e-324, 1.7e308):
        assert _predict(method, [level] * 60, 3).tolist() == [level] * 3


def test_direction_of_last_value_forecasts() -> None:
    """Matches the seasonal model and a count made by hand."""
    dates = pd.date_range("2025-01-01", periods=300)
    prices = {f"shop {k}": _prices(0.2, seed=k) for k in range(4)}
    data = pd.concat(
        pd.DataFrame({"unique_id": name, "ds": dates, "y": values})
        for name, values in prices.items()
    )
    models = {
        "last": statistical.statistical_model("naive"),
        "seasonal": baselines.seasonal(1),
    }
    predictor = predictors.Predictor(1).fit(data, models, windows=60)
    board = predictor.leaderboard().set_index("model")
    recent = np.array([values[-61:] for values in prices.values()])
    misses = np.mean(recent[:, 1:] != recent[:, :-1])
    assert board.at["last", "miss_rate"] == pytest.approx(misses)
    assert board.at["last", "score"] == board.at["seasonal", "score"]


_WEEK = np.array([5.0, 2, 0, -1, -3, -4, 1])


@pytest.mark.parametrize("options", [{}, {"alpha": None}, {"period": 7}])
def test_theta_fits_its_rate_and_the_season(options: dict) -> None:
    """Without noise the best rate follows the line and Theta halves it."""
    time = np.arange(35)
    values = 0.5 * time - 10 + _WEEK[time % 7]
    actual = _predict("theta", values[:28], 7, **options)
    halved = 0.25 * (time[28:] + 27) - 10
    np.testing.assert_allclose(actual, halved + _WEEK, atol=1e-5)


def test_theta_with_a_rate_alone_ignores_the_season() -> None:
    """Averages a least-squares line and a smoothed second line."""
    time = np.arange(35)
    values = 30 + 0.5 * time + np.resize(_WEEK, 35)
    actual = _predict("theta", values[:28], 7, alpha=0.3)
    line = np.polyval(np.polyfit(time[:28], values[:28], 1), time)
    level, *later = 2 * values[:28] - line[:28]
    for value in later:
        level += 0.3 * (value - level)
    np.testing.assert_allclose(actual, (line[28:] + level) / 2)
    seasonal = _predict("theta", values[:28], 7, alpha=0.3, period=7)
    assert np.ptp(seasonal) > 5 > np.ptp(actual)


@pytest.mark.parametrize(
    ("options", "shortest"),
    [
        ({}, 1),
        ({"alpha": 0.3}, 2),
        ({"alpha": 0.3, "period": None}, 1),
        ({"period": 1}, 1),
        ({"period": 7}, 14),
    ],
)
def test_theta_saves_its_settings(options: dict, shortest: int) -> None:
    """A saved rate alone and the settings of today stay two models."""
    values = 9 + np.resize(_WEEK, 28) + np.arange(28) ** 1.5
    model = statistical.statistical_model("theta", **options)
    saved = _local_recipes.encode(model)
    settings = saved["parameters"]
    assert settings == {"alpha": None, "period": None, **options} or (
        settings == options == {"alpha": 0.3}
    )
    assert _local_recipes.encode(_local_recipes.decode(saved)) == saved
    np.testing.assert_array_equal(
        _predict("theta", values, 3, **settings),
        _predict("theta", values, 3, **options),
    )
    needed = _local_minimum.resolve("theta", model, settings)
    assert needed.rows(horizon=3) == shortest
    _predict("theta", values[:shortest], 3, **options)
    if shortest > 1:
        with pytest.raises(ValueError):
            _predict("theta", values[: shortest - 1], 3, **options)
