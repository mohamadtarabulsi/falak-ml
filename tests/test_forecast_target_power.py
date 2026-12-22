# SPDX-License-Identifier: SUL-1.0
"""Check invertible local and global target preprocessing."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model
from sklearn import preprocessing

from falak_ml import forecast


def _panel():
    """Returns a positive panel with two very different series."""
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 40),
            "ds": np.tile(pd.date_range("2020", periods=40), 2),
            "y": np.r_[np.exp(np.linspace(-2, 2, 40)), np.full(40, 11.0)],
        }
    )


def test_boxcox():
    """A symmetric log grid selects a near-zero local exponent."""

    def check(history, future, *, freq):
        assert freq == "D"
        np.testing.assert_allclose(
            history.y.iloc[:40], np.linspace(-2, 2, 40), atol=1e-5
        )
        np.testing.assert_allclose(history.y.iloc[40:], 0)
        return forecast.model("naive")(history, future, freq=freq)

    model = forecast.transform(check, boxcox=True)
    result = forecast.predict(_panel(), {"m": model}, horizon=5)
    np.testing.assert_allclose(result.prediction, result.reference)


def _walks(count):
    steps = np.random.default_rng([0, 4]).normal(0.01, 0.1, (count, 30))
    return pd.DataFrame(
        {
            "unique_id": np.repeat([f"s{i:02}" for i in range(count)], 30),
            "ds": np.tile(pd.date_range("2024-01-01", periods=30), count),
            "y": 50 * np.exp(steps.cumsum(axis=1)).ravel(),
        }
    )


@pytest.mark.parametrize("library", ["pandas", "polars"])
def test_growth_beyond_every_observation(library):
    """A power never bounds how far a forecast can rise."""
    regression = linear_model.LinearRegression()
    data = _walks(20)
    if library == "pandas":
        recipe = forecast.regression(
            regression, lags=(1, 2, 7), windows=(), ewm=(), calendar=False
        )
        recipe = forecast.transform(recipe, boxcox=True, differences=1)
        rows = forecast.fit_regression(data, recipe, horizon=14).predict()
    else:
        engine = pytest.importorskip("polars")
        rows = forecast.fit_polars(
            engine.from_pandas(data),
            {"line": regression},
            horizon=14,
            freq="D",
            lags=(1, 2, 7),
            boxcox=True,
            differences=1,
        ).predict()
    values = np.asarray(rows["prediction"], dtype=float)
    assert np.isfinite(values).all() and (values > 0).all()


def test_forecasts_below_zero_stop_at_zero():
    """A falling line crosses zero, where the values of a power end."""
    data = _panel()
    data["y"] = np.tile(np.linspace(100, 4, 40), 2)
    drift = forecast.transform(
        lambda history, future, *, freq: future.assign(
            prediction=history.groupby("unique_id")["y"].last().mean()
            - 0.2 * (future.groupby("unique_id").cumcount() + 1)
        ),
        boxcox=True,
    )
    path = forecast.predict(data, {"m": drift}, horizon=9, freq="D")
    values = path["prediction"].to_numpy().reshape(2, 9)
    assert (np.diff(values, axis=1) <= 0).all()
    assert (values[:, 0] > 0).all() and (values[:, -1] == 0).all()


def test_a_tiny_observation_keeps_the_others_exact():
    """One value a million times smaller must not stop the whole table."""
    data = _panel()
    data.loc[data["unique_id"].eq("b"), "y"] = 100 + np.arange(40.0)
    data.loc[60, "y"] = 1e-9
    model = forecast.transform(forecast.model("naive"), boxcox=True)
    rows = forecast.predict(data, {"m": model}, horizon=1)
    expected = data.groupby("unique_id")["y"].last()
    np.testing.assert_allclose(rows["prediction"], expected)


def test_fold_global_transform():
    """Refit one scaler on the released panel, with no state on the template."""
    scaler = preprocessing.StandardScaler(copy=False)

    def mean(history, future, *, freq):
        assert freq == "D"
        assert history.y.mean() == pytest.approx(0)
        assert history.y.std(ddof=0) == pytest.approx(1)
        assert history.y.iloc[:35].mean() < 0
        return future.assign(prediction=0.0)

    model = forecast.transform(mean, global_transformer=scaler)
    data = _panel()
    data.loc[data.ds.eq(data.ds.max()), "y"] = 1234567.0
    saved = data.copy()
    result = forecast.backtest(data, {"m": model}, horizon=2, windows=3)
    for origin, frame in result.groupby("origin"):
        np.testing.assert_allclose(
            frame.prediction, data.loc[data.ds < origin, "y"].mean()
        )
    pd.testing.assert_frame_equal(data, saved)
    assert not hasattr(scaler, "mean_")


def test_global_differencing():
    """Undo first differences before applying the inverse column transform."""
    data = _panel()
    data["y"] = np.arange(len(data))
    model = forecast.transform(
        forecast.model("naive"),
        global_transformer=preprocessing.RobustScaler(),
        differences=1,
        scale=True,
    )
    result = forecast.backtest(data, {"trend": model}, horizon=3, windows=2)
    np.testing.assert_allclose(result.prediction, result.actual)


@pytest.mark.parametrize(
    "settings",
    [
        {"log1p": True, "boxcox": True},
        {"boxcox": 1},
        {"global_transformer": preprocessing.StandardScaler(), "boxcox": True},
        {"global_transformer": object()},
    ],
)
def test_bad_transforms(settings):
    """Reject incompatible transforms before the first fit."""
    with pytest.raises(ValueError):
        forecast.transform(forecast.model("naive"), **settings)


def test_bad_values():
    """Reject both invalid inputs and undefined inverses."""

    def invalid(history, future, *, freq):
        assert len(history) and freq == "D"
        return future.assign(prediction=-10.0)

    model = forecast.transform(invalid, boxcox=True)
    with pytest.raises(ValueError, match="positive"):
        forecast.predict(_panel().assign(y=0.0), {"m": model}, horizon=1)
    model = forecast.transform(
        invalid,
        global_transformer=preprocessing.FunctionTransformer(
            lambda x: x.ravel(), check_inverse=False
        ),
    )
    with pytest.raises(ValueError, match="shape"):
        forecast.predict(_panel(), {"m": model}, horizon=1)


def _pandas(**options):
    """Backtests a transformed regression on the pandas route."""
    recipe = forecast.transform(forecast.regression(lags=(1,)), **options)
    return forecast.backtest(_panel(), {"m": recipe}, horizon=2, windows=1)


def _pipeline(step, shared):
    recipe = forecast.PanelPipeline(
        forecast.PanelStep(step, global_fit=shared)
    ).wrap(forecast.regression(lags=(1,)))
    return forecast.backtest(_panel(), {"m": recipe}, horizon=2, windows=1)


def _polars(**options):
    pytest.importorskip("polars")
    return forecast.polars_cv(
        forecast.to_polars(_panel()), horizon=2, windows=1, **options
    )


class _Clipped(preprocessing.StandardScaler):
    """Loses the size of values far from the mean."""

    def transform(self, X, copy=None):
        return np.clip(super().transform(X, copy), -1, 1)


@pytest.mark.parametrize(
    "step", [preprocessing.FunctionTransformer(np.log1p), _Clipped()]
)
@pytest.mark.parametrize(
    "route",
    [
        lambda step: _pandas(global_transformer=step),
        lambda step: _pandas(steps=[step]),
        lambda step: _pipeline(step, shared=True),
        lambda step: _pipeline(step, shared=False),
        lambda step: _polars(global_transformer=step),
        lambda step: _polars(target_transforms=["log1p", step]),
    ],
)
def test_every_route_refuses_a_lossy_transformer(route, step):
    """Without this check the forecasts come back in the wrong units."""
    name = type(step).__name__
    with pytest.raises(ValueError, match=f"{name} cannot invert its own"):
        route(step)


def test_a_transformer_may_learn_from_a_sample():
    """QuantileTransformer cuts off the few values beyond its sample."""
    values = np.random.default_rng(0).normal(100, 10, size=(4_000, 1))
    data = pd.DataFrame(
        {
            "unique_id": np.repeat(list("abcd"), 1_000),
            "ds": np.tile(pd.date_range("2022-01-01", periods=1_000), 4),
            "y": values[:, 0],
        }
    )
    step = preprocessing.QuantileTransformer(subsample=1_000, random_state=0)
    restored = step.inverse_transform(step.fit_transform(values))
    assert not np.allclose(restored, values)
    model = forecast.regression(lags=(1,), windows=(), calendar=False)
    recipe = forecast.transform(model, global_transformer=step)
    found = forecast.predict(data, {"m": recipe}, horizon=2)["prediction"]
    assert found.between(90, 110).all()


@pytest.mark.parametrize("unit", [1e-12, 1e9])
def test_inverse_check_follows_the_unit(unit):
    """Rounding passes in large units and half of a tiny value does not."""
    data = _panel()
    data["y"] = np.where(np.arange(80) % 7, data["y"], 0) * unit

    def run(step):
        model = forecast.regression(lags=(1,))
        recipe = forecast.transform(model, steps=[step])
        return forecast.predict(data, {"m": recipe}, horizon=2)

    assert np.isfinite(run(preprocessing.StandardScaler())["prediction"]).all()
    with pytest.raises(ValueError, match="cannot invert"):
        run(preprocessing.FunctionTransformer(lambda values: values / 2))


def test_step_errors_name_the_transformer_and_the_targets():
    """Say which step failed and on which numbers."""
    log = preprocessing.FunctionTransformer(np.log, np.exp)
    data = _panel().assign(y=0.0)
    recipe = forecast.transform(forecast.regression(), steps=[log])
    message = "FunctionTransformer exceeds the numeric range .* from 0 to 0"
    with pytest.raises(ValueError, match=message):
        forecast.predict(data, {"m": recipe}, horizon=2)
    with pytest.raises(ValueError, match="Normalizer has no inverse_transf"):
        forecast.transform(
            forecast.regression(), steps=[preprocessing.Normalizer()]
        )
