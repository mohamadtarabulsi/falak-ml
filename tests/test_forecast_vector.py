# SPDX-License-Identifier: SUL-1.0
"""Verifies joint vector forecasts, recursive shocks and publication times."""

import numpy as np
import pandas as pd
import pytest
from scipy import optimize
from sklearn import linear_model

from falak_ml import forecast


def _panel(values, horizon=0):
    """Builds an aligned calendar, optionally with empty future labels."""
    dates = pd.date_range("2024-01-01", periods=len(values) + horizon)
    names = list("abcde")[: values.shape[1]]
    return (
        pd.DataFrame(values, index=dates[: len(values)], columns=names)
        .reindex(dates)
        .rename_axis("ds")
        .reset_index()
        .melt("ds", var_name="unique_id", value_name="y")
    )


def _matrix(result):
    """Aligns predictions by timestamp and series name."""
    return result.pivot(
        index="ds", columns="unique_id", values="prediction"
    ).to_numpy()


@pytest.mark.parametrize("difference", [0, 1])
@pytest.mark.parametrize("constant", [True, False])
@pytest.mark.parametrize("alpha", [0, 0.8])
def test_joint_recurrence(difference, constant, alpha):
    """Cross-checks joint lag order and scaling with independent ridge fits."""
    values = np.random.default_rng(12).normal(size=(90, 3)) + [5, -1, 0]
    history = np.diff(values, n=difference, axis=0)
    center = history.mean(axis=0) if constant else np.zeros(3)
    scale = np.sqrt(np.mean((history - center) ** 2, axis=0))
    normalized = (history - center) / scale
    design = np.hstack((normalized[1:-1], normalized[:-2]))
    models = [
        linear_model.Ridge(alpha=alpha, fit_intercept=constant).fit(design, y)
        for y in normalized[2:].T
    ]
    path = list(normalized)
    for _ in range(7):
        row = np.concatenate((path[-1], path[-2]))[None, :]
        path.append([model.predict(row)[0] for model in models])
    expected = np.asarray(path[-7:]) * scale + center
    if difference:
        expected = np.cumsum(expected, axis=0) + values[-1]
    model = forecast.varima((2, difference, 0), constant=constant, alpha=alpha)
    data = _panel(values).sample(frac=1, random_state=50)
    result = forecast.predict(data, {"joint": model}, horizon=7)
    np.testing.assert_allclose(_matrix(result), expected, atol=1e-12)


def test_leading_indicator():
    """A separate fit on the response cannot see a new leading signal."""
    driver = np.random.default_rng(91).normal(size=50)
    driver[-1] = 9
    data = _panel(np.column_stack((driver, np.roll(driver, 1))))
    models = {"joint": forecast.varima(), "separate": forecast.arima((1, 0, 0))}
    result = forecast.run(
        data, models, horizon=1, windows=3, ensemble=False, select=False
    )
    future = result.future.query("unique_id == 'b'").set_index("model")
    assert future.loc["joint", "prediction"] == pytest.approx(9)
    assert abs(future.loc["separate", "prediction"]) < 1
    past = result.backtest.query("unique_id == 'b' and model == 'joint'")
    np.testing.assert_allclose(past.prediction, past.actual)


def test_known_on_another_series():
    """Each equation uses target-date regressors from the whole panel."""
    signal = np.random.default_rng(11).normal(size=(45, 2))
    changes = signal[:, ::-1] * [10, -2] + [3, -5]
    levels = changes.cumsum(axis=0)
    data = _panel(levels[:-3], horizon=3)
    data["planned"] = signal.T.ravel()
    data["known_at"] = pd.Timestamp("2023-12-01")
    models = {"joint": forecast.varima((1, 1, 0))}
    result = forecast.predict(data, models, horizon=3, known=("planned",))
    np.testing.assert_allclose(_matrix(result), levels[-3:])
    data.loc[data.index[-1], "known_at"] = data.ds.iloc[-3]
    with pytest.raises(ValueError, match="before origin"):
        forecast.predict(data, models, horizon=3, known=("planned",))


def test_joint_publication_bridge():
    """A single late observation truncates the whole vector at that date."""
    values = np.random.default_rng(45).normal(size=(70, 3)).cumsum(axis=0)
    data = _panel(values)
    data["available_at"] = data.ds
    data.loc[67, "available_at"] = data.ds.max() + pd.Timedelta(1, unit="D")
    data.loc[data.ds >= data.ds.iloc[67], "y"] = 1e9
    models = {"vector": forecast.varima((1, 1, 0))}
    actual = forecast.predict(data, models, horizon=4)
    expected = forecast.predict(_panel(values[:-3]), models, horizon=7)
    assert (actual.bridge == 3).all()
    np.testing.assert_allclose(_matrix(actual), _matrix(expected)[-4:])


def test_moving_average():
    """Known cross-series shocks propagate for exactly two future periods."""
    shocks = np.random.default_rng(228).normal(size=(1300, 2))
    shocks[-1] = [1.5, -2.0]
    first = np.array([[0.1, 0.32], [-0.24, 0.05]])
    second = np.array([[0.0, -0.17], [0.24, 0.0]])
    data = shocks.copy()
    data[1:] += shocks[:-1] @ first
    data[2:] += shocks[:-2] @ second
    model = forecast.varima((0, 0, 2), constant=False)
    result = forecast.predict(_panel(data), {"ma": model}, horizon=5)
    expected = [shocks[-1] @ first + shocks[-2] @ second, shocks[-1] @ second]
    np.testing.assert_allclose(_matrix(result)[:2], expected, atol=0.16)
    np.testing.assert_array_equal(_matrix(result)[2:], 0.0)


def test_conditional_gradient(monkeypatch):
    """Checks both the reverse filter and constrained MA derivative."""
    rng = np.random.default_rng(123)
    minimize = optimize.minimize
    errors = []

    def check(fun, initial, args, **kwargs):
        raw = rng.normal(scale=0.2, size=initial.shape)
        errors.append(
            optimize.check_grad(
                lambda x: fun(x, *args)[0], lambda x: fun(x, *args)[1], raw
            )
        )
        return minimize(fun, initial, args=args, **kwargs)

    monkeypatch.setattr(optimize, "minimize", check)
    data = _panel(rng.normal(size=(55, 3)))
    model = forecast.varima((1, 0, 2), alpha=0.35)
    forecast.predict(data, {"vector": model}, horizon=2)
    assert len(errors) == 1 and errors[0] < 1e-4


def test_optimizer_budget():
    """A failed iterative fit must not silently return its initial VAR."""
    data = _panel(np.random.default_rng(111).normal(size=(50, 2)))
    model = forecast.varima((1, 0, 1), max_iter=1, alpha=0.5)
    with pytest.raises(ValueError, match="converge"):
        forecast.predict(data, {"joint": model}, horizon=2)


@pytest.mark.parametrize("order", [(1, 0, 1), (0, 0, 1)])
def test_constant_and_rescaled(order):
    """Constant series and small-unit series survive scaling and inversion."""
    values = np.random.default_rng(220).normal(size=(80, 3))
    values[:, 1] = 18
    units = np.array([1e-17, 1, 1e4])
    models = {"joint": forecast.varima(order, alpha=1)}
    first = _matrix(forecast.predict(_panel(values), models, horizon=6))
    other = _matrix(forecast.predict(_panel(values * units), models, horizon=6))
    np.testing.assert_allclose(first, other / units, atol=1e-7)
    np.testing.assert_allclose(first[:, 1], 18.0)


def test_direct_input():
    """Direct calls validate time alignment and restore the input key order."""
    data = _panel(np.random.default_rng(22).normal(size=(24, 2)), horizon=2)
    history = data.dropna()
    future = data[data.y.isna()].drop(columns="y").iloc[::-1]
    model = forecast.varima()
    output = model(history, future, freq="D")
    pd.testing.assert_frame_equal(
        output.drop(columns="prediction"),
        future[["unique_id", "ds"]].reset_index(drop=True),
    )
    with pytest.raises(ValueError, match="regular"):
        model(history.iloc[1:], future, freq="D")
    with pytest.raises(ValueError, match="Only history"):
        model(history, future.assign(y=16), freq="D")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"order": (0, 1, 0)},
        {"order": (1, True, 1)},
        {"order": (1, -1, 1)},
        {"order": (1, 1, 9)},
        {"order": (49, 0, 0)},
        {"order": (1, 1)},
        {"alpha": -1},
        {"alpha": np.inf},
        {"alpha": np.nan},
        {"alpha": True},
        {"constant": 0},
        {"max_iter": 0},
    ],
)
def test_invalid_settings(kwargs):
    """Invalid orders and fit options fail at model construction."""
    with pytest.raises(ValueError):
        forecast.varima(**kwargs)


def test_short_and_wide():
    """Ridge permits more predictors than rows, but still needs history."""
    data = _panel(np.random.default_rng(22).normal(size=(9, 5)))
    model = forecast.varima((2, 0, 0))
    with pytest.raises(ValueError, match="history"):
        forecast.predict(data, {"var": model}, horizon=2)
    with pytest.raises(ValueError, match="at least two"):
        forecast.predict(data[data.unique_id == "a"], {"var": model}, horizon=2)
    ridge = forecast.varima((2, 0, 0), alpha=0.5)
    result = forecast.predict(data, {"ridge": ridge}, horizon=2)
    assert np.isfinite(result.prediction).all()
    with pytest.raises(ValueError, match="history"):
        forecast.predict(data, {"ridge": ridge}, horizon=2, max_history=2)


def test_unrepresentable_differences():
    """An overflowing first difference fails without returning predictions."""
    values = np.tile([[1e308, -1e308], [-1e308, 1e308]], (10, 1))
    with pytest.raises(ValueError, match="numerical"):
        forecast.predict(
            _panel(values), {"joint": forecast.varima((1, 1, 0))}, horizon=2
        )


def test_nonfinite_solver(monkeypatch):
    """A solver returning nonfinite weights must not corrupt the output."""
    solve = np.linalg.lstsq

    def invalid(*args, **kwargs):
        weights, *rest = solve(*args, **kwargs)
        weights[0, 0] = np.nan
        return weights, *rest

    monkeypatch.setattr(np.linalg, "lstsq", invalid)
    values = np.random.default_rng(30).normal(size=(20, 2))
    with pytest.raises(ValueError, match="nonfinite"):
        forecast.predict(
            _panel(values), {"joint": forecast.varima()}, horizon=1
        )
