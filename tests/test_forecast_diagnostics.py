# SPDX-License-Identifier: SUL-1.0
"""Check decomposition identities, regression statistics and plot data."""

import io
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _diagnostic_inputs as inputs
from falak_ml.forecast import diagnostic_plots as plots
from falak_ml.forecast import diagnostics as diag
from falak_ml.forecast import panel

pytest.importorskip("statsmodels", minversion="0.15")


def _example():
    return np.random.default_rng(0).normal(size=200)


@pytest.mark.parametrize("method", ["additive", "stl", "mstl"])
def test_components(method):
    """Recovers a linear trend and multiple harmonics, retaining dates."""
    time = np.arange(210)
    trend = 10 + time / 5
    weekly = 4 * np.cos(2 * np.pi * time / 7)
    values = pd.Series(
        trend + weekly, index=pd.date_range("2024-01-01", periods=210)
    )
    period = 7
    if method == "mstl":
        values += 2 * np.sin(2 * np.pi * time / 30)
        period = [30, 7]
    parts = diag.decompose(values, period, method=method)
    assert parts.index.equals(values.index)
    if method == "mstl":
        np.testing.assert_allclose(
            parts.seasonal, parts.seasonal_7 + parts.seasonal_30
        )
        assert (
            parts.seasonal_7.corr(pd.Series(weekly, index=values.index)) > 0.99
        )
    else:
        np.testing.assert_allclose(parts.seasonal, weekly, atol=1e-10)
        np.testing.assert_allclose(parts.trend, trend)
    np.testing.assert_allclose(
        values, parts.trend + parts.seasonal + parts.residual
    )
    np.testing.assert_allclose(
        diag.detrend(values, period, method=method), values - parts.trend
    )
    np.testing.assert_allclose(
        diag.deseasonalize(values, period, method=method),
        values - parts.seasonal,
    )


def test_factorization():
    """Multiplicative adjustments divide the original by each component."""
    values = np.tile([6, 8, 10], 10)
    parts = diag.decompose(values, 3, method="multiplicative")
    np.testing.assert_allclose(parts.trend, 8)
    np.testing.assert_allclose(parts.deseasonalized, 8)
    np.testing.assert_allclose(parts.detrended, values / 8)
    np.testing.assert_allclose(
        parts.trend * parts.seasonal * parts.residual, values
    )


def test_publication_cutoff():
    """A delayed label stays outside the smoother at the forecast origin."""
    dates = pd.date_range("2023-07-01", periods=200)
    frame = pd.DataFrame(
        {
            "ds": dates,
            "y": _example(),
            "available_at": dates + pd.Timedelta(2, "D"),
        }
    )
    origin = dates[-10]
    history, _ = panel.prepare(frame).window(origin, 1)
    expected = diag.decompose(history.y, 7, method="mstl", robust=True)
    frame.loc[frame.available_at >= origin, "y"] = 1e8
    updated, _ = panel.prepare(frame).window(origin, 1)
    assert updated.ds.max() == dates[-13]
    pd.testing.assert_frame_equal(
        diag.decompose(updated.y, 7, method="mstl", robust=True), expected
    )


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"period": 1}, "distinct"),
        ({"period": []}, "nonempty"),
        ({"period": (7, 7), "method": "mstl"}, "distinct"),
        ({"period": [7, 14]}, "mstl"),
        ({"period": [7, 14], "method": "mstl"}, "cycles"),
        ({"period": 15}, "cycles"),
        ({"period": 7, "method": "classical"}, "Unknown"),
        ({"period": 7, "robust": True}, "robust"),
        ({"period": 7, "method": "multiplicative"}, "positive"),
    ],
)
def test_bad_cycles(kwargs, reason):
    """Rejects cycles that would be silently ignored or unsupported."""
    with pytest.raises(ValueError, match=reason):
        diag.decompose(np.arange(28), **kwargs)


def test_negative_extrapolation():
    """Positive samples can yield a negative extrapolated trend."""
    with pytest.raises(ValueError, match="stay positive"):
        diag.decompose(np.arange(1, 51) ** 3, 7, method="multiplicative")


def test_unit_root_statistic():
    """Derives the no-lag Dickey-Fuller statistic by least squares."""
    data = _example()
    design = np.column_stack((np.ones(len(data) - 1), data[:-1]))
    coef, rss, *_ = np.linalg.lstsq(design, np.diff(data), rcond=None)
    covariance = rss[0] * np.linalg.inv(design.T @ design) / (len(data) - 3)
    result = diag.stationarity(data, max_lag=0)
    assert result.loc["ADF", "lags"] == 0
    assert result.loc["ADF", "statistic"] == pytest.approx(
        coef[1] / np.sqrt(covariance[1, 1])
    )
    assert result.loc["KPSS", "p_relation"] == ">"
    assert result.loc["KPSS", "p_value"] == 0.1
    walk = diag.stationarity(data.cumsum())
    assert walk.loc["KPSS", "p_relation"] == "<"
    assert walk.loc["KPSS", "p_value"] == 0.01
    detrended = diag.stationarity(data + np.arange(200), regression="ct")
    assert detrended.loc["KPSS", "null"] == "trend stationary"
    middle = diag.stationarity(np.random.default_rng(5).normal(size=200))
    assert middle.loc["KPSS", "p_relation"] == "="


@pytest.mark.parametrize(
    "values,kwargs,reason",
    [
        ([0, 1, 2], {}, "four"),
        (np.ones(12), {}, "constant"),
        (range(40), {}, "varying"),
        (_example(), {"regression": "nc"}, "regression"),
        (_example(), {"max_lag": False}, "max_lag"),
        (_example(), {"max_lag": 99}, "max_lag"),
    ],
)
def test_invalid_stationarity(values, kwargs, reason):
    """Refuses undefined regressions and impossible lags."""
    with pytest.raises(ValueError, match=reason):
        diag.stationarity(values, **kwargs)


def _lagged_pair():
    predictor = _example()
    noise = np.random.default_rng(91).normal(size=len(predictor))
    return np.roll(predictor, 1) + noise, predictor


def test_granger_direction_and_holm():
    """Recreates the F statistic from the two regression sums of squares."""
    target, predictor = _lagged_pair()
    report = diag.granger(target, predictor, max_lag=3)
    design = np.column_stack((np.ones(199), target[:-1], predictor[:-1]))
    _, full, *_ = np.linalg.lstsq(design, target[1:], rcond=None)
    _, nested, *_ = np.linalg.lstsq(design[:, :2], target[1:], rcond=None)
    expected = (nested[0] - full[0]) / (full[0] / 196)
    assert report.loc[1, "f_statistic"] == pytest.approx(expected)
    assert report.loc[1, "df_den"] == 196
    assert report.loc[1, "p_holm"] < 1e-8
    ordered = report.sort_values("p_value")
    adjusted = np.maximum.accumulate(ordered.p_value.to_numpy() * [3, 2, 1])
    np.testing.assert_allclose(ordered.p_holm, np.minimum(adjusted, 1))
    assert (
        diag.granger(target=predictor, predictor=target).loc[1, "p_value"]
        > 0.05
    )


def test_undefined_granger():
    """Detects rank loss, exact fits and insufficient samples."""
    target, predictor = _lagged_pair()
    with pytest.raises(ValueError, match="Insufficient"):
        diag.granger(target, predictor, max_lag=67)
    with pytest.raises(ValueError, match="rank deficient"):
        diag.granger(target, target)
    with pytest.raises(ValueError, match="undefined"):
        diag.granger(np.roll(predictor, 1), predictor)


def test_indexes():
    """Forbids silent shifts and mixed indexed and unindexed pairs."""
    target, predictor = _lagged_pair()
    dates = pd.date_range("2022-01-01", periods=len(target))
    indexed = pd.Series(target, index=dates)
    with pytest.raises(ValueError, match="identical"):
        diag.granger(indexed, pd.Series(predictor, index=dates.shift(1)))
    with pytest.raises(ValueError, match="identical"):
        diag.granger(pd.Series(target), predictor)
    for index in (
        dates[::-1],
        dates.delete(100),
        pd.RangeIndex(len(dates)).delete(100),
        dates.strftime("%Y-%m-%d"),
    ):
        with pytest.raises(ValueError, match="regular"):
            diag.decompose(pd.Series(target[: len(index)], index=index), 7)


def test_plot_data():
    """Tests real figure rendering, counts and cross-correlation direction."""
    pytest.importorskip("matplotlib")
    target, predictor = _lagged_pair()
    dates = pd.period_range("2024-01", periods=len(target), freq="M")
    parts = diag.decompose(
        pd.Series(target, index=dates), [7, 12], method="mstl"
    )
    figure = plots.plot_decomposition(parts)
    assert len(figure.axes) == 5
    np.testing.assert_allclose(
        figure.axes[2].lines[0].get_ydata(), parts.seasonal_7
    )
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    assert buffer.getvalue().startswith(b"\x89PNG")
    elapsed = pd.timedelta_range("0D", periods=len(target))
    residuals = plots.plot_residuals(pd.Series(target, index=elapsed), bins=9)
    assert sum(bar.get_height() for bar in residuals.axes[1].patches) == len(
        target
    )
    assert len(plots.plot_correlations(target).axes) == 2
    cross = plots.plot_correlations(target, predictor, max_lag=8)
    points = cross.axes[-1].collections[-1].get_offsets()
    assert len(points) == 9
    assert np.argmax(points[:, 1]) == 1


def test_plot_limits():
    """Rejects invalid tables, infinite bands and overlong lag sequences."""
    with pytest.raises(ValueError, match="decompose"):
        plots.plot_decomposition(pd.DataFrame())
    for alpha in [1, 1e-30, np.nan, None]:
        with pytest.raises(ValueError, match="alpha"):
            plots.plot_residuals(_example(), alpha=alpha)
    with pytest.raises(ValueError, match="half"):
        plots.plot_correlations(_example(), max_lag=100)


def test_optional_import():
    """Reports the extra to install if an analysis backend is absent."""
    with pytest.raises(ImportError, match=r"falak-ml\[diagnostics\]"):
        inputs.backend("statsmodels.missing_diagnostics")


def test_undefined_statistics(monkeypatch):
    """Rejects a backend returning undefined values without an exception."""
    backend = inputs.backend("statsmodels.tsa.stattools")
    monkeypatch.setattr(
        backend,
        "adfuller",
        lambda *a, **kw: SimpleNamespace(statistic=np.nan, pvalue=0),
    )
    with pytest.raises(ValueError, match="Undefined ADF"):
        diag.stationarity(_example())
    monkeypatch.setattr(
        backend,
        "grangercausalitytests",
        lambda *a, **kw: {1: ({"ssr_ftest": (np.inf, 0, 20, 1)},)},
    )
    with pytest.raises(ValueError, match="Nonfinite Granger"):
        diag.granger(*_lagged_pair())


def test_undefined_components(monkeypatch):
    """Refuses to plot or publish a failed decomposition or correlation."""
    backend = inputs.backend("statsmodels.tsa.seasonal")
    data = _example()
    broken = SimpleNamespace(trend=data, seasonal=data, resid=np.nan)
    monkeypatch.setattr(backend, "seasonal_decompose", lambda *a, **kw: broken)
    with pytest.raises(ValueError, match="nonfinite components"):
        diag.decompose(data, 7)
    pytest.importorskip("matplotlib")
    backend = inputs.backend("statsmodels.tsa.stattools")
    missing = SimpleNamespace(acf=np.array([np.nan]), confint=None)
    monkeypatch.setattr(backend, "acf", lambda *a, **kw: missing)
    with pytest.raises(ValueError, match="nonfinite correlations"):
        plots.plot_residuals(data)
