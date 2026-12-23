# SPDX-License-Identifier: SUL-1.0
"""Verify smoothing laws, innovation propagation and release clocks."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _innovations
from falak_ml.forecast import smoothing_distribution as smoothing
from falak_ml.forecast.smoothing_distribution import _innovations as _draw


def _data(values, delay=0):
    """Make one series with a fixed reporting lag."""
    days = pd.date_range("2021-01-01", periods=len(values))
    return pd.DataFrame(
        {
            "ds": days,
            "y": values,
            "available_at": days + pd.Timedelta(delay, "D"),
        }
    )


@pytest.mark.parametrize("code", ["AAN", "MAN"])
def test_joint_reference(code):
    """Match each simulated value from an independent damped ETS engine."""
    ets = pytest.importorskip("statsmodels.tsa.exponential_smoothing.ets")
    values = [5.0, 4.0, 6.0, 7.0, 8.0, 7.0, 4.0, 9.0, 7.0, 5.0]
    reference = ets.ETSModel(
        values,
        error="add" if code[0] == "A" else "mul",
        trend="add",
        damped_trend=True,
        initialization_method="known",
        initial_level=values[0],
        initial_trend=0,
    ).smooth([0.4, 0.08, 0.91])
    errors = np.random.default_rng(4).normal(size=(4, 6)) * 0.1
    expected = reference.simulate(
        nsimulations=4, anchor="end", repetitions=6, random_errors=errors
    )
    rollout = _innovations.ets_candidate(code, 1, True)[0]
    # The reference uses beta directly. Here beta is a fraction of alpha.
    _, _, actual = rollout(values, [0.4, 0.2, 0.91], 4, draw=lambda *_: errors)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)


def test_fitted_level_paths():
    """The first surprise changes all later draws by the fitted level gain."""
    data = _data([0.0, 1.0, 2.0])
    model = smoothing.ets_samples(
        "ANN", num_samples=40, method="parametric", seed=4
    )
    paths = forecast.probabilistic(data, {"x": model}, horizon=3)
    # Squared error 1 + (2 - alpha)^2 is minimized at the upper bound.
    alpha = 0.9999
    level = alpha + alpha * (2 - alpha)
    scale = np.sqrt((1 + (2 - alpha) ** 2) / 2)
    errors = np.random.default_rng(4).normal(0, scale, (3, 40))
    expected = level + errors
    expected[1:] += alpha * errors[:-1].cumsum(axis=0)
    draws = paths.pivot(index="horizon", columns="sample", values="prediction")
    np.testing.assert_allclose(draws, expected)


def test_complex_path():
    """Check a complex level and potential recursion with nonzero shocks."""
    rollout = _innovations.complex_candidate("none", 1)[0]
    errors = np.array([[1.0, -2.0], [3.0, 4.0], [0.0, 0.0]])
    _, _, paths = rollout([0, 2], [1.5, 0.75], 3, draw=lambda *_: errors)
    # After observations the level is 1.5 and the potential is 4.5.
    first = 1.5 + errors[0]
    level = 0.375 + 0.75 * errors[0]
    potential = -0.75 + 2.25 * errors[0]
    third = level - 0.25 * potential + 0.75 * errors[1]
    np.testing.assert_allclose(paths, [first, level + errors[1], third])


@pytest.mark.parametrize("kind", ["add", "mul"])
def test_seasonal_feedback(kind):
    """Each seasonal shock feeds back into its phase one cycle later."""
    code = "AAA" if kind == "add" else "AAM"
    rollout = _innovations.ets_candidate(code, 2, False)[0]
    params = [0.5, 0.0, 0.25]
    errors = np.array([[2.0, -1.0], [0.0, 0.0], [0.0, 0.0]])
    _, _, future = rollout([10.0] * 4, params, 3, draw=lambda *_: errors)
    level = 10 + 0.5 * errors[0]
    effects = 0.25 * errors[0]
    third = level + effects if kind == "add" else level * (1 + effects / 10)
    np.testing.assert_allclose(future, [10 + errors[0], level, third])


@pytest.mark.parametrize("method", ["bootstrap", "parametric"])
def test_relative_innovations(method):
    """Multiplicative errors retain positive factors and the intended scale."""
    residuals = [-0.6, 0.3, 0.9]
    factors = 1 + _draw(
        residuals,
        True,
        rng=np.random.default_rng(11),
        shape=(2, 50000),
        method=method,
    )
    assert factors.min() > 0
    assert factors.mean() == pytest.approx(1, abs=0.01)
    if method == "bootstrap":
        np.testing.assert_allclose(
            np.unique(factors), [1 / 3, 13 / 12, 19 / 12]
        )
    else:
        assert factors.var() == pytest.approx(0.42, abs=0.025)


@pytest.mark.parametrize(
    ("point", "distribution"),
    [
        (forecast.auto_ces, smoothing.auto_ces_samples),
        (forecast.auto_ets, smoothing.auto_ets_samples),
    ],
)
def test_zero_shocks_preserve_selected_structure(point, distribution):
    """The selected point and distribution models agree without innovations."""
    data = _data(np.arange(20) % 3 - 1)
    model = distribution(period=3, num_samples=5)
    points = forecast.predict(data, {"x": point(period=3)}, horizon=5)
    rows = forecast.probabilistic(data, {"x": model}, horizon=5)
    np.testing.assert_allclose(
        rows.prediction, np.repeat(points.prediction, 5), atol=1e-10
    )


@pytest.mark.parametrize(
    "model",
    [
        smoothing.ets_samples("MNN", num_samples=20),
        smoothing.auto_ets_samples(num_samples=20),
        smoothing.auto_ces_samples(num_samples=20),
    ],
)
def test_bridge_and_late_label(model):
    """Simulate the missing first step even if it is never scored."""
    values = [5.0, 4.0, 6.0, 7.0, 8.0, 7.0, 4.0, 9.0, 7.0, 5.0]
    direct = forecast.probabilistic(_data(values), {"x": model}, horizon=4)
    delayed = forecast.probabilistic(
        _data(values + [-10000], delay=1), {"x": model}, horizon=3
    )
    assert delayed.bridge.eq(1).all()
    fields = ["ds", "sample", "prediction"]
    pd.testing.assert_frame_equal(
        direct.loc[direct.horizon > 1, fields].reset_index(drop=True),
        delayed[fields],
    )
    assert delayed.prediction.nunique() > 20


def test_marginal_quantiles_and_index_order():
    """Compare empirical reductions across reordered series and time steps."""
    data = _data([8, 12, 13, 16, 13, 10, 15, 11])
    history = pd.concat([data.assign(unique_id=uid) for uid in ("b", "a")])
    history = history.drop(columns="available_at").sample(
        frac=1, random_state=1
    )
    future = pd.DataFrame(
        {
            "unique_id": ["b", "a", "a", "b"],
            "ds": pd.to_datetime(["2021-01-10", "2021-01-09"] * 2),
        }
    )
    levels = (0.1, 0.5, 0.9)
    paths = smoothing.ets_samples("MNN", num_samples=37)
    summary = smoothing.ets_samples("MNN", num_samples=37, quantiles=levels)
    samples = paths(history, future, freq="D")
    rows = summary(history, future, freq="D")
    pd.testing.assert_frame_equal(
        rows[["unique_id", "ds"]].iloc[::3].reset_index(drop=True), future
    )
    draws = samples.prediction.to_numpy().reshape(4, -1)
    assert (draws > 0).all()
    assert not np.array_equal(draws[0], draws[2])
    np.testing.assert_allclose(
        rows.prediction, np.quantile(draws, levels, axis=1).T.ravel()
    )


def test_calibration_only_uses_released_scores():
    """A label released exactly at issue time cannot affect fitted bands."""
    models = {"ets": smoothing.ets_samples("ANN", quantiles=(0.1, 0.5, 0.9))}

    def evaluate(data):
        rows = forecast.probabilistic(
            data, models, horizon=2, windows=12, step=2
        )
        cutoff = sorted(rows.origin.unique())[8]
        return forecast.conformalized_quantiles(
            rows[rows.origin < cutoff], rows[rows.origin == cutoff], level=0.8
        )

    data = _data(np.arange(60) % 5, delay=1)
    result = evaluate(data)
    assert result.n_calibration.tolist() == [8, 7]
    data.loc[data.available_at == result.origin.iloc[0], "y"] = 100000
    pd.testing.assert_frame_equal(result, evaluate(data))


def test_bad_simulation():
    """Reject invalid distribution settings and undefined positive states."""
    with pytest.raises(ValueError, match="bootstrap"):
        smoothing.auto_ces_samples(method="invalid")
    with pytest.raises(ValueError, match="at least two"):
        forecast.probabilistic(
            _data([1, 2]), {"x": smoothing.ets_samples("ANN")}, horizon=3
        )


@pytest.mark.parametrize("code", ["AAM", "MAA", "AMN", "AMA", "MMM"])
def test_path_stops_above_zero(code):
    """A crash keeps a multiplicative path positive for all later dates."""
    rollout, params = _innovations.ets_candidate(code, 2, False)[:2]
    crash = -100.0 if code[0] == "A" else -1.0
    shocks = np.array([[0.0, crash], [0.0, crash], [0.0, 0.0], [0.0, 0.0]])
    values = [1, 2, 1, 2]
    paths = rollout(values, params, 4, draw=lambda *_: shocks)[2]
    plain = rollout(values, params, 4)[2]
    np.testing.assert_allclose([row[0] for row in paths], plain)
    crashed = np.array([row[1] for row in paths])
    assert np.isfinite(crashed).all()
    assert crashed[:2].tolist() == [0.01, 0.01]
    assert (crashed > 0).all() and (crashed[2:] < plain[2:]).all()


def test_volatile_positive_series_simulates():
    """Automatic paths of a series that nearly reaches zero stay finite."""
    rng = np.random.default_rng(3)
    values = np.exp(rng.normal(0, 1.5, 60)).cumsum() % 7 + 0.01
    rows = forecast.probabilistic(
        _data(values),
        {
            "x": smoothing.auto_ets_samples(
                num_samples=200, method="parametric"
            ),
            "fixed": smoothing.ets_samples("AMN", num_samples=200),
        },
        horizon=8,
    )
    assert np.isfinite(rows.prediction).all()
    assert (rows.prediction[rows.model == "fixed"] > 0).all()


def test_no_initialization_error_in_bootstrap():
    """Resample only the two centered innovations following the first level."""
    model = smoothing.ets_samples("ANN", num_samples=50)
    rows = forecast.probabilistic(_data([0, 1, 3]), {"x": model}, horizon=1)
    # Conditional errors 1 and 2.0001, the latter after smoothing with 0.9999.
    center = 0.9999 + 0.9999 * 2.0001
    np.testing.assert_allclose(
        np.unique(rows.prediction), [center - 0.50005, center + 0.50005]
    )


def test_simulated_level_overflow():
    """Reject a normalized state that cannot be rescaled to the target unit."""
    with pytest.raises(ValueError, match="finite range"):
        forecast.probabilistic(
            _data([0.0, 6.0e307, 1.65e308]),
            {"x": smoothing.ets_samples("ANN", num_samples=4)},
            horizon=1,
        )
