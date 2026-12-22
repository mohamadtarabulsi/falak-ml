# SPDX-License-Identifier: SUL-1.0
"""Check state simulation against statsmodels and released histories."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import winter


def _history(n=35):
    """Return positive series with noisy weekly patterns."""
    t = np.arange(n)
    dates = pd.date_range("2025-01-01", periods=n + 3)
    rng = np.random.default_rng(12)
    values = 10 + t * 0.2 + np.sin(t * 2 * np.pi / 7) + rng.normal(size=n)
    return (
        pd.DataFrame({"unique_id": "a", "ds": dates[:n], "y": values}),
        pd.DataFrame({"unique_id": "a", "ds": dates[n:]}),
    )


@pytest.mark.parametrize("bootstrap,error", [(True, "add"), (False, "mul")])
def test_reference(bootstrap, error):
    """Match provider outputs and preserve path identity on shuffled panels."""
    provider = pytest.importorskip("statsmodels.tsa.holtwinters")
    history, future = _history()
    history = pd.concat([history, history.assign(unique_id="b")])
    future = pd.concat([future, future.assign(unique_id="b")]).sample(
        frac=1, random_state=4
    )
    options = dict(trend="add", seasonal="mul", damped_trend=True)
    direct = provider.ExponentialSmoothing(
        history.y.iloc[:35].to_numpy(), seasonal_periods=7, **options
    ).fit()
    point = winter.holt_winters(period=7, **options)
    model = winter.holt_winters_samples(
        period=7,
        seed=11,
        bootstrap=bootstrap,
        error=error,
        num_samples=32,
        **options,
    )
    points = point(history.iloc[::-1], future, freq="D")
    state = np.random.get_state()
    rows = model(history.iloc[::-1], future, freq="D")
    np.testing.assert_equal(state, np.random.get_state())
    pd.testing.assert_frame_equal(
        rows.iloc[::32, :2].reset_index(drop=True),
        future.reset_index(drop=True),
    )
    rng = np.random.default_rng(11)
    for name in ["a", "b"]:
        observed = points[points.unique_id == name].sort_values("ds")
        np.testing.assert_allclose(observed.prediction, direct.forecast(3))
        expected = direct.simulate(
            3,
            repetitions=32,
            anchor="end",
            rng=rng,
            random_errors="bootstrap" if bootstrap else None,
            error=error,
        )
        actual = rows[rows.unique_id == name].pivot(
            index="ds", columns="sample", values="prediction"
        )
        np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("n,h", [(1, 1), (6, 1), (1, 3), (50, 3)])
def test_quantiles(n, h):
    """Compare marginal quantiles of deterministic repeated sample calls."""
    pytest.importorskip("statsmodels")
    history, future = _history()
    options = dict(
        num_samples=n,
        trend=None,
        initialization_method="known",
        initial_level=8,
        fit_options={"optimized": False, "smoothing_level": 0.3},
    )
    raw = winter.holt_winters_samples(**options)(history, future[:h], freq="D")
    model = winter.holt_winters_samples(quantiles=[0.9, 0.1], **options)
    result = model(history, future[:h], freq="D")
    expected = np.quantile(
        raw.prediction.to_numpy().reshape(h, n), [0.9, 0.1], axis=1
    )
    np.testing.assert_allclose(result.prediction, expected.T.ravel())
    np.testing.assert_array_equal(result["quantile"], [0.9, 0.1] * h)


def test_release():
    """Compute intermediate steps from fitted state despite delayed reports."""
    pytest.importorskip("statsmodels")
    history, _ = _history()
    history["available_at"] = history.ds + pd.Timedelta(2, "D")
    model = winter.holt_winters_samples(num_samples=4)
    rows = forecast.probabilistic(history, {"hw": model}, horizon=2, windows=1)
    assert rows.horizon.tolist() == [1] * 4 + [2] * 4
    observed = history.iloc[:-4].drop(columns="available_at")
    future = history[["unique_id", "ds"]].iloc[-4:]
    expected = model(observed, future, freq="D")
    np.testing.assert_allclose(rows.prediction, expected.prediction.iloc[-8:])


def test_constant():
    """Handle zero residual variance without warning in the fit."""
    pytest.importorskip("statsmodels")
    history, future = _history()
    rows = winter.holt_winters_samples(trend=None)(
        history.assign(y=0), future, freq="D"
    )
    assert (rows.prediction == 0).all()


@pytest.mark.parametrize(
    "settings",
    [
        {"period": 2},
        {"seasonal": "add"},
        {"trend": "flat"},
        {"damped_trend": True, "trend": None},
        {"error": None},
        {"fit_options": 1},
        {"fit_options": {"method": "bh"}},
        {"fit_options": {"remove_bias": True}},
        {"use_boxcox": True},
        {"seed": False},
        {"num_samples": -1},
        {"quantiles": [1.0]},
    ],
)
def test_settings(settings):
    """Reject invalid settings before calling the provider."""
    with pytest.raises(ValueError):
        winter.holt_winters_samples(**settings)


def test_input():
    """Do not drop known covariates or draw from ill-defined error laws."""
    history, future = _history(4)
    sample = winter.holt_winters_samples
    with pytest.raises(ValueError, match="known"):
        sample()(history.assign(x=1), future.assign(x=1), freq="D")
    with pytest.raises(ValueError, match="two"):
        sample(period=3, seasonal="mul")(history, future, freq="D")
    with pytest.raises(ValueError, match="positive"):
        sample(error="mul")(history.assign(y=-1), future, freq="D")
    with pytest.raises(ValueError, match="more than"):
        sample()(history, future, freq="D")
