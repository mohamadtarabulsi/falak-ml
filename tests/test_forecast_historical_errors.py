# SPDX-License-Identifier: SUL-1.0
"""Historical forecast errors across issue dates, leads and series."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.historical_errors import ResidualReport, residuals


def _series(name, scale, count=42):
    dates = pd.date_range("2025-01-01", periods=count)
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": dates,
            "available_at": dates,
            "y": scale * np.arange(count, dtype=float),
        }
    )


def _backtest():
    return forecast.backtest(
        _series("a", 1),
        {"last": forecast.seasonal(1)},
        horizon=2,
        windows=2,
        step=1,
    )


def test_runner_overlapping_origins_and_scale():
    """The two slopes have equal average magnitude and opposite signs."""
    panel = pd.concat([_series("a", 2), _series("b", -2)])
    result = forecast.run(
        panel,
        {"last": forecast.seasonal(1), "cycle": forecast.seasonal(2)},
        horizon=3,
        windows=4,
        step=1,
        ensemble=False,
        select=False,
    )
    report = residuals(result, metric="squared")
    assert isinstance(report, ResidualReport)
    assert len(report.rows) == 2 * 2 * 3 * 4
    assert report.rows.duplicated(["model", "unique_id", "ds"]).any()
    assert "residual" not in result.backtest
    row = report.by_series.set_index(["model", "unique_id"]).loc[("last", "b")]
    assert row.n == 12
    assert row.mean_residual == pytest.approx(-4)
    assert row.mae == pytest.approx(4)
    assert row.rmse == pytest.approx(np.sqrt(56 / 3))
    assert row.mean_score == pytest.approx(56 / 3)
    np.testing.assert_allclose(report.by_origin.mean_residual, 0, atol=1e-10)
    assert report.by_origin.n.tolist() == [6] * 8
    by_lead = report.by_horizon.set_index(["model", "horizon"])
    assert by_lead.loc[("last", 3), "mae"] == 6
    assert by_lead.loc[("cycle", 1), "mae"] == 4
    shuffled = result.backtest.sample(frac=1, random_state=3)
    pd.testing.assert_frame_equal(
        report.rows, residuals(shuffled, metric="squared").rows
    )
    with pytest.raises(ValueError, match="one model"):
        report.to_components(horizon=1)
    with pytest.raises(ValueError, match="one horizon"):
        report.to_components(model="last")
    series = report.to_components(model="last", horizon=3)
    assert series.to_array().shape == (4, 2, 1)
    np.testing.assert_array_equal(series.to_array()[:, :, 0], [[6, -6]] * 4)
    restored = series.to_frame()
    assert restored.available_at.equals(restored.ds)
    path = report.to_components(
        model="last", origin=report.rows.origin.min(), value="score"
    )
    np.testing.assert_array_equal(path.to_array()[:, 0, 0], [4, 16, 36])


def test_regression_distinguishes_refit_diagnostics():
    result = forecast.regression_backtest(
        _series("a", 1),
        {"linear": forecast.regression()},
        horizon=3,
        windows=4,
        refit=False,
    )
    estimates = residuals(result)
    pd.testing.assert_frame_equal(
        estimates.rows, residuals(result.predictions).rows
    )
    with pytest.raises(ValueError, match="out-of-sample"):
        residuals(result.fitted)
    assert len(estimates.rows) == 12
    assert "mean_score" not in estimates.by_series
    with pytest.raises(ValueError, match="recorded score"):
        estimates.to_components(value="score")


def test_staggered_ends_keep_individual_leads_and_no_padding():
    panel = pd.concat([_series("a", 1), _series("b", 2, 65)])
    output = forecast.backtest_staggered(
        panel, forecast.regression(), horizon=2, windows=3
    )
    report = residuals(output, last_points_only=True)
    assert report.by_origin.n.tolist() == [1] * 6
    assert report.by_horizon.horizon.tolist() == [2]
    assert report.by_series.n.tolist() == [3, 3]
    with pytest.raises(ValueError, match="a has no row for 3 of 6"):
        report.to_components()


def test_last_lead_before_filter_and_delayed_labels():
    rows = _backtest()
    first = rows.origin.min()
    second = rows.origin.max()
    late = second + pd.Timedelta(4, "D")
    rows.loc[rows.ds == second, "available_at"] = late
    # The first origin's final label is released after the second's.
    seen = []

    def loss(actual, prediction):
        seen.extend(actual)
        result = np.square(actual - prediction)
        actual[:] = 0
        return result

    report = residuals(rows, metric=loss, last_points_only=True, as_of=late)
    assert report.rows.origin.tolist() == [second]
    assert report.rows.score.tolist() == [4]
    assert report.rows.actual.tolist() == seen == [41]
    with pytest.raises(ValueError, match="No released"):
        residuals(rows, as_of=first)
    with pytest.raises(ValueError, match="No released"):
        residuals(rows, as_of=second, last_points_only=True)
    assert residuals(rows, as_of=second).rows.residual.tolist() == [1]


@pytest.mark.parametrize("label", ["sample", "quantile"])
def test_distribution_medians(label):
    rows = _backtest()
    edges = [0, 1, 2, 3] if label == "sample" else [0.1, 0.5, 0.9]
    shifts = [-50, -3, 1, 10] if label == "sample" else [-10, -1, 4]
    long = pd.concat(
        [
            rows.assign(prediction=rows.actual + bias, **{label: level})
            for level, bias in zip(edges, shifts)
        ]
    )
    report = residuals(long.sample(frac=1, random_state=40), metric="absolute")
    assert report.rows.residual.tolist() == [1] * 4
    assert report.by_series.mean_score.tolist() == [1]
    if label == "quantile":
        with pytest.raises(ValueError, match="median quantile"):
            residuals(long.loc[long[label] != 0.5])
    long.iloc[0, long.columns.get_loc("actual")] += 1
    with pytest.raises(ValueError, match="metadata"):
        residuals(long)


def test_extreme_draws_and_scores():
    rows = _backtest().assign(actual=0.0, prediction=1e308)
    long = pd.concat([rows.assign(sample=i) for i in range(2)])
    report = residuals(long, metric="absolute")
    assert report.by_series.rmse.item() == 1e308
    assert report.by_series.mean_score.item() == 1e308
    with pytest.raises(ValueError, match="finite"):
        residuals(rows, metric="squared")
    with pytest.raises(ValueError, match="range"):
        residuals(rows.assign(actual=-1e308))
    perfect = residuals(rows.assign(prediction=0.0), metric="squared")
    assert perfect.by_series.rmse.item() == 0
    assert perfect.by_series.mean_score.item() == 0


def test_conflicting_targets_and_invalid_predictions():
    rows = _backtest().sort_values(["origin", "horizon"], ignore_index=True)
    other = rows.assign(model="other")
    for name, value in [("actual", 0), ("available_at", rows.ds.max())]:
        with pytest.raises(ValueError, match="Conflicting"):
            residuals(pd.concat([rows, other.assign(**{name: value})]))
    with pytest.raises(ValueError, match="Duplicate"):
        residuals(pd.concat([rows, rows]))
    with pytest.raises(ValueError, match="train_end"):
        residuals(rows.assign(train_end=rows.origin))
    with pytest.raises(ValueError, match="Missing forecast"):
        residuals(rows.drop(columns="actual"))
    with pytest.raises(ValueError, match="positive integer"):
        residuals(rows).to_components(horizon=True)
    with pytest.raises(ValueError, match="boolean"):
        residuals(rows, last_points_only="no")
    rows.loc[1, "ds"] = rows.ds.iloc[0]
    rows.loc[1, "available_at"] = rows.ds.iloc[0]
    rows.loc[1, "actual"] = rows.actual.iloc[0]
    with pytest.raises(ValueError, match="Inconsistent target dates"):
        residuals(rows)


@pytest.mark.parametrize(
    "metric", ["rmse", lambda y, p: np.mean(y - p), lambda y, p: y * np.inf]
)
def test_metric_must_return_one_finite_value_per_forecast(metric):
    with pytest.raises(ValueError, match="metric"):
        residuals(_backtest(), metric=metric)
