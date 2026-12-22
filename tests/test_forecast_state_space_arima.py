# SPDX-License-Identifier: SUL-1.0
"""Checks state-space holdouts, trend semantics and identification warnings."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _local_minimum
from falak_ml.forecast import state_space as ss


def _panel(values: np.ndarray) -> pd.DataFrame:
    count, width = values.shape
    dates = pd.date_range("2025-03-01", periods=count)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(list("ABC")[:width], count),
            "ds": np.tile(dates, width),
            "y": values.T.ravel(),
        }
    )


# Eight-step holdouts from Darts 0.48.1. See docs/state-space.md for the recipe.
@pytest.mark.parametrize(
    "width, difference, trend, expected",
    [
        (
            1,
            0,
            None,
            [
                0.8765813,
                0.6386668,
                -0.8830776,
                0.053737,
                0.1661194,
                -0.9036892,
                0.3865575,
                -0.7107612,
            ],
        ),
        (
            1,
            0,
            "ct",
            [
                0.7994491,
                0.5629111,
                -0.9718955,
                -0.0294959,
                0.0822878,
                -0.9969691,
                0.3014971,
                -0.8054758,
            ],
        ),
        (
            1,
            1,
            "t",
            [
                47.8827964,
                47.7742059,
                46.9544693,
                47.4359872,
                47.4816789,
                46.9025818,
                47.5707878,
                46.9771511,
            ],
        ),
        (
            2,
            0,
            None,
            [
                0.688847,
                0.4557558,
                -1.0166691,
                -0.0152159,
                0.0385707,
                -1.0080496,
                0.3094816,
                -0.8333871,
                0.3414262,
                0.1192406,
                -0.4780397,
                0.1004476,
                0.0229646,
                -0.4257531,
                0.2377899,
                -0.3768654,
            ],
        ),
        (
            2,
            1,
            "c",
            [
                48.296718,
                48.9097504,
                47.9999517,
                48.1164569,
                48.2941091,
                47.390626,
                47.8426554,
                47.1210637,
                48.1832746,
                48.3432609,
                47.881957,
                48.0184116,
                48.0770477,
                47.6692321,
                47.9485569,
                47.5923868,
            ],
        ),
    ],
)
def test_held_out_points(
    width: int, difference: int, trend: str | None, expected: list[float]
) -> None:
    pytest.importorskip("statsmodels")
    rng = np.random.default_rng(7)
    driver = rng.normal(size=(118, 1))
    values = rng.multivariate_normal([0, 0], [[1, 0.7], [0.7, 1]], size=118)
    values += driver * np.array([1, 0.5])
    if difference:
        values = 50 + np.cumsum(values, axis=0)
    data = _panel(values[:, :width])
    data["x"] = np.tile(driver[:, 0], width)
    data["known_at"] = data.ds.min() - pd.Timedelta(1, "D")
    factory = ss.state_space_arima if width == 1 else ss.state_space_varima
    model = factory((1, difference, 0), trend=trend, covariates=True)
    rows = forecast.backtest(
        data, {"model": model}, horizon=8, windows=1, known=("x",)
    ).sort_values(["unique_id", "ds"])
    # The search ends at slightly different points on different computers.
    np.testing.assert_allclose(rows.prediction, expected, atol=1e-3)


def test_polynomial_and_distributions() -> None:
    backend = pytest.importorskip("statsmodels.tsa.arima.model")
    values = np.random.default_rng(12).normal(size=(90, 1))
    history = _panel(values)
    future = _panel(np.zeros((94, 1))).tail(4).drop(columns="y")
    reference = backend.ARIMA(values, order=(1, 0, 0), trend="ct").fit()
    point = ss.state_space_arima(trend=[1, 1])
    model = ss.state_space_quantiles(point, quantiles=(0.05, 0.95))
    rows = model(history, future, freq="D")
    expected = reference.get_forecast(steps=4).conf_int(alpha=0.1)
    np.testing.assert_allclose(rows.prediction, expected.ravel())
    draw = ss.state_space_samples(point, num_samples=3)
    paths = draw(history, future, freq="D")
    assert len(paths) == 12
    pd.testing.assert_frame_equal(paths, draw(history, future, freq="D"))


def test_unreleased_levels_do_not_change_joint_forecast() -> None:
    pytest.importorskip("statsmodels")
    data = _panel(
        np.random.default_rng(17).normal(size=(110, 2)).cumsum(axis=0)
    )
    data["available_at"] = data.ds + pd.Timedelta(2, "D")
    models = {"changes": ss.state_space_varima((1, 1, 0))}
    rows = forecast.predict(data, models, horizon=3)
    data.loc[data.ds >= data.ds.max() - pd.Timedelta(1, "D"), "y"] += 1e6
    pd.testing.assert_frame_equal(
        rows, forecast.predict(data, models, horizon=3)
    )


def test_mixed_order_requires_opt_in_and_emits_diagnostic() -> None:
    errors = pytest.importorskip("statsmodels.tools.sm_exceptions")
    shocks = np.random.default_rng(7).normal(size=(120, 2))
    values = shocks.copy()
    ar = np.array([[0.4, -0.1], [0.1, 0.75]])
    ma = np.array([[0.6, 0.1], [-0.1, 0.4]])
    for index in range(1, len(values)):
        values[index] += ar @ values[index - 1] + ma @ shocks[index - 1]
    with pytest.raises(ValueError, match="pure VAR"):
        ss.state_space_varima((1, 0, 1))
    model = ss.state_space_varima((1, 0, 1), allow_mixed=True)
    with pytest.warns(errors.EstimationWarning, match="identification"):
        rows = forecast.predict(_panel(values), {"mixed": model}, horizon=1)
    np.testing.assert_allclose(
        rows.sort_values("unique_id").prediction,
        [1.24360826, -3.02729783],
        atol=1e-4,
    )


@pytest.mark.parametrize("trend", [[], [1, 2], [True], 1, "x"])
def test_invalid_trend(trend) -> None:
    with pytest.raises(ValueError, match="trend"):
        ss.state_space_arima(trend=trend)


def test_deterministic_terms() -> None:
    assert ss.state_space_arima(trend=[0, 0]).trend == "n"
    assert ss.state_space_arima((0, 1, 0)).trend == "n"
    assert ss.state_space_arima(seasonal_order=(0, 1, 0, 7)).trend == "n"
    with pytest.raises(ValueError, match="degrees"):
        ss.state_space_arima((1, 1, 0), trend="c")
    with pytest.raises(ValueError, match="degrees"):
        ss.state_space_arima(
            (1, 1, 0), seasonal_order=(0, 1, 0, 7), trend=[0, 1]
        )
    with pytest.raises(TypeError, match="boolean"):
        ss.state_space_varima(allow_mixed=1)
    with pytest.raises(ValueError, match="trend"):
        ss.varmax(trend=(1, 1))


_CHOSEN = [
    (([12, 1], 1, 0), (0, 0, 0, 0)),
    (((3,), 0, [1, 4]), (0, 0, 0, 0)),
    ((0, 1, 1), (0, 0, [2], 6)),
]


@pytest.mark.parametrize(("order", "seasonal"), _CHOSEN)
def test_chosen_lags_match_statsmodels(order, seasonal) -> None:
    arima = pytest.importorskip("statsmodels.tsa.arima.model")
    sarimax = pytest.importorskip("statsmodels.tsa.statespace.sarimax")
    shocks = np.random.default_rng(5).normal(size=(150, 1))
    values = 30 + shocks + 0.6 * np.roll(shocks, 12, axis=0)
    if order[1]:
        values = np.cumsum(values - 30, axis=0)
    data = _panel(values)
    options = {"seasonal_order": seasonal}
    models = {
        "arima": ss.state_space_arima(order, **options),
        "sarimax": ss.sarimax(order, trend="n", **options),
    }
    rows = forecast.predict(data, models, horizon=14)
    references = {
        "arima": arima.ARIMA(values, order=order, **options).fit(),
        "sarimax": sarimax.SARIMAX(values, order=order, **options).fit(disp=0),
    }
    for name, reference in references.items():
        np.testing.assert_allclose(
            rows.loc[rows["model"] == name, "prediction"],
            reference.forecast(14),
            rtol=1e-6,
        )


def test_chosen_lags_survive_saving_and_find_a_planted_cycle(tmp_path) -> None:
    pytest.importorskip("statsmodels")
    values = np.random.default_rng(9).normal(size=(120, 1))
    for index in range(7, 120):
        values[index] += 0.9 * values[index - 7]
    data = _panel(values)
    models = {
        "chosen": ss.state_space_arima(([1, 7], 0, 0)),
        "short": ss.state_space_arima((2, 0, 0)),
    }
    predictor = forecast.Predictor(7).fit(data, models=models, windows=4)
    board = predictor.leaderboard().set_index("model")
    assert board.loc["chosen", "mae"] < 0.8 * board.loc["short", "mae"]
    predictor.save(tmp_path / "model")
    loaded = forecast.Predictor.load(tmp_path / "model")
    pd.testing.assert_frame_equal(loaded.predict(), predictor.predict())


@pytest.mark.filterwarnings("ignore:Non-invertible starting MA")
def test_chosen_lags_do_not_run_away() -> None:
    """On these random walks, statsmodels alone goes as far as 1e26."""
    pytest.importorskip("statsmodels")
    walks = [
        100 + np.random.default_rng(seed).normal(size=90).cumsum()
        for seed in (2, 3, 12)
    ]
    models = {
        "arima": ss.state_space_arima(([1, 7], 1, 1)),
        "sarimax": ss.sarimax(([1, 7], 1, 1), trend="n"),
    }
    rows = forecast.predict(_panel(np.stack(walks, axis=1)), models, horizon=14)
    last = np.tile(np.repeat([walk[-1] for walk in walks], 14), 2)
    assert np.abs(rows["prediction"] - last).max() < 5


def test_chosen_lags_need_history_for_the_largest() -> None:
    """A list of lags uses up as much history as the full order."""
    for order in [(12, 1, 0), ([1, 12], 1, 0), (0, 1, [12])]:
        model = ss.state_space_arima(order)
        assert _local_minimum.state(model) == 16
        short = _panel(np.random.default_rng(3).normal(size=(15, 1)))
        with pytest.raises(ValueError, match="Insufficient history"):
            forecast.predict(short, {"model": model}, horizon=1)


@pytest.mark.parametrize(
    ("order", "message"),
    [
        (([1, 1], 0, 0), "distinct lags"),
        (([], 0, 0), "distinct lags"),
        (([0, 1], 0, 0), "positive integer"),
        (([1.5], 0, 0), "positive integer"),
        ((1, [1], 0), "nonnegative integer"),
        (("1", 0, 0), "nonnegative integer"),
    ],
)
def test_invalid_chosen_lags(order, message) -> None:
    with pytest.raises(ValueError, match=message):
        ss.state_space_arima(order)
    with pytest.raises(ValueError, match="nonnegative integer"):
        ss.state_space_varima(([1, 2], 0, 0))
