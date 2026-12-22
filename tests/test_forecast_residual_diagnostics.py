# SPDX-License-Identifier: SUL-1.0
"""Calendar, publication and numerical tests for held-out diagnostics."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml import forecast
from falak_ml.forecast.error_diagnostics import residual_diagnostics


def _history(values, *, freq="D"):
    dates = pd.date_range("2021-01-01", periods=len(values), freq=freq)
    return pd.DataFrame(
        {
            "model": "base",
            "unique_id": "west",
            "ds": dates,
            "origin": dates,
            "available_at": dates + pd.Timedelta(hours=3),
            "horizon": 1,
            "prediction": 0.0,
            "actual": values,
        }
    )


def test_manual_correlations_and_ljung_box():
    """Checks the biased ACF by pairing each value with its lag."""
    errors = [1, 2, -1, 0, -2] * 4
    result = residual_diagnostics(_history(errors), max_lag=2)
    energy = sum(x * x for x in errors)
    expected = []
    for lag in [1, 2]:
        products = (a * b for a, b in zip(errors[lag:], errors))
        expected.append(sum(products) / energy)
    first = 20 * 22 * expected[0] ** 2 / 19
    second = first + 20 * 22 * expected[1] ** 2 / 18
    np.testing.assert_allclose(result.lags.acf, expected)
    np.testing.assert_allclose(result.lags.ljung_box, [first, second])
    # The chi-square survival function at two degrees of freedom.
    assert result.summary.ljung_box_p.item() == pytest.approx(
        math.exp(-second / 2)
    )
    assert result.summary.mean_residual.item() == pytest.approx(0)
    assert result.summary["std"].item() == pytest.approx(math.sqrt(2))


def test_reference_statistics():
    diagnostic = pytest.importorskip("statsmodels.stats.diagnostic")
    errors = np.random.default_rng(361).exponential(size=53)
    result = residual_diagnostics(_history(errors), max_lag=100)
    expected = diagnostic.acorr_ljungbox(errors, lags=10)
    np.testing.assert_allclose(result.lags.ljung_box, expected.lb_stat)
    np.testing.assert_allclose(result.lags.ljung_box_p, expected.lb_pvalue)
    assert result.summary.normality_p.item() == pytest.approx(
        stats.normaltest(errors).pvalue
    )


def test_staggered_forecasts_and_delayed_releases():
    """Does not silently join neighboring errors across withheld outcomes."""
    past = _history(np.arange(30))
    cutoff = past.available_at.iloc[-1]
    past.loc[3, "available_at"] = cutoff
    other = past.iloc[5:].assign(unique_id="east")
    rows = pd.concat([past, other]).sample(frac=1, random_state=7)
    result = residual_diagnostics(rows, as_of=cutoff)
    summary = result.summary.set_index("unique_id")
    assert summary.at["west", "observed_fraction"] == pytest.approx(28 / 29)
    assert summary.at["west", "status"] == "gaps"
    assert summary.at["east", "status"] == "ok"
    assert summary.at["east", "n"] == 24
    assert set(result.lags.unique_id) == {"east"}
    assert (result.rows.available_at < cutoff).all()
    leaked = rows.assign(
        actual=rows.actual.where(rows.available_at < cutoff, 9999)
    )
    revised = residual_diagnostics(leaked, as_of=cutoff)
    pd.testing.assert_frame_equal(revised.summary, result.summary)
    pd.testing.assert_frame_equal(revised.lags, result.lags)
    with pytest.raises(ValueError, match="gaps"):
        result.plot(unique_id="west")
    with pytest.raises(ValueError, match="Select one"):
        result.plot()


def test_irregular_month_starts_and_constant_series():
    monthly = _history(np.arange(9), freq="MS")
    report = residual_diagnostics(monthly, freq="MS")
    assert report.lags.lag.tolist() == [1]
    assert report.lags.ljung_box_p.isna().all()
    missing = monthly.drop(index=[2, 3])
    result = residual_diagnostics(missing, freq="MS")
    assert result.summary.scheduled.item() == 9
    assert result.summary.status.item() == "gaps"
    assert result.lags.empty
    fixed = _history(np.ones(30) * 0.1)
    assert residual_diagnostics(fixed).summary.status.item() == "constant"
    assert residual_diagnostics(fixed.iloc[:4]).summary.status.item() == "short"
    assert residual_diagnostics(fixed).lags.empty


def test_large_errors_and_fine_grid():
    errors = np.array([1e308, -1e308] * 12)
    result = residual_diagnostics(_history(errors))
    assert result.summary["std"].item() == pytest.approx(1e308)
    assert result.lags.acf[0] == pytest.approx(-23 / 24)
    with pytest.raises(ValueError, match="Rescale"):
        result.plot()
    with pytest.raises(ValueError, match="horizon"):
        result.plot(horizon=True)
    with pytest.raises(ValueError, match="unique_id"):
        result.plot(unique_id=False)
    # A nanosecond cadence cannot be safely expanded over several weeks.
    sparse = residual_diagnostics(_history(errors), freq="ns")
    assert sparse.summary.scheduled.item() == 1 + 23 * 86400 * 10**9


def test_backtest_with_overlapping_targets_and_plot():
    pytest.importorskip("matplotlib")
    pytest.importorskip("statsmodels")
    data = _history(np.sin(np.arange(100) / 7))
    run = forecast.run(
        data[["ds", "unique_id", "actual"]].rename(columns={"actual": "y"}),
        {"last": forecast.seasonal(1), "weekly": forecast.seasonal(7)},
        windows=30,
        step=1,
        horizon=2,
        select=False,
        ensemble=False,
    )
    result = residual_diagnostics(run)
    assert result.summary.n.tolist() == [30] * 4
    figure = result.plot(model="last", unique_id="west", horizon=2, bins=7)
    timeline, distribution, _ = figure.axes
    dates, values = timeline.lines[0].get_data()
    expected = run.backtest.query("model == 'last' and horizon == 2")
    np.testing.assert_array_equal(dates, expected.ds)
    np.testing.assert_allclose(values, expected.actual - expected.prediction)
    x, count = distribution.lines[0].get_data()
    fitted = stats.norm.pdf(x, values.mean(), values.std())
    np.testing.assert_allclose(count, fitted * np.ptp(values) * len(values) / 7)


def test_median_quantile_attribution():
    past = _history(np.arange(1, 26, dtype=float))
    parts = [
        past.assign(quantile=q, prediction=q * 10) for q in (0.1, 0.5, 0.9)
    ]
    report = residual_diagnostics(pd.concat(parts))
    assert report.summary.n.item() == 25
    assert report.summary.mean_residual.item() == pytest.approx(8)


def test_reject_unaligned_dates_and_ambiguous_targets():
    past = _history(np.arange(10))
    with pytest.raises(ValueError, match="align"):
        residual_diagnostics(past, freq="2D")
    with pytest.raises(ValueError, match="align"):
        residual_diagnostics(past, freq="MS")
    with pytest.raises(ValueError, match="max_lag"):
        residual_diagnostics(past, max_lag=False)
    with pytest.raises(ValueError, match="Duplicate target"):
        residual_diagnostics(
            pd.concat(
                [
                    past,
                    past.iloc[[0]].assign(origin=pd.Timestamp("2020-12-31")),
                ]
            )
        )


def test_many_lags_match_direct_correlation():
    errors = np.random.default_rng(167).normal(size=1000)
    report = residual_diagnostics(_history(errors), max_lag=120)
    centered = errors - errors.mean()
    expected = np.correlate(centered, centered, mode="full")[len(errors) - 1 :]
    np.testing.assert_allclose(
        report.lags.acf, expected[1:121] / expected[0], atol=1e-13
    )
