# SPDX-License-Identifier: SUL-1.0
"""Paired priorities and distribution losses on staggered calendars."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _staggered():
    """Two forecasts in one series and one in another."""
    dates = pd.to_datetime(["2026-02-01", "2026-02-02", "2026-03-10"])
    base = pd.DataFrame(
        {
            "model": "base",
            "unique_id": ["A", "A", "B"],
            "origin": dates[[0, 0, 2]],
            "horizon": [1, 2, 1],
            "ds": dates,
            "available_at": dates + pd.Timedelta(hours=6),
            "actual": [1.0, 2.0, 9.0],
            "prediction": [2.0, 1.0, 5.0],
            "reference": [1.5, 1.5, 8.0],
        }
    )
    candidate = base.assign(model="candidate", prediction=[1.0, 3.0, 15.0])
    return base, candidate.iloc[::-1]


def test_pooled_and_series_average():
    """Compute a weighted mean of ratios and a ratio of weighted sums."""
    base, candidate = _staggered()
    policy = {
        "series_weight": {"A": 2, "B": 3},
        "horizon_weight": (1, 3),
        "baseline": "base",
    }
    # In date order, weights 2, 6, 3 and absolute errors 0, 1, 6.
    scores = forecast.weighted_scores(base, candidate, **policy)
    result = scores.set_index("model").loc["candidate"]
    assert result.n == 3
    assert result.mae == pytest.approx(24 / 11)
    assert result.rmse == pytest.approx(np.sqrt(114 / 11))
    assert result.wape == pytest.approx(24 / 41)
    assert result.relative_mae == pytest.approx(24 / 20)
    assert result.win_rate == pytest.approx(2 / 11)
    assert result.tie_rate == pytest.approx(6 / 11)

    report = forecast.weighted_scores(
        pd.concat([candidate, base]), series_average=True, **policy
    )
    macro = report.set_index("model").loc["candidate"]
    assert macro.n == 3 and macro.n_misses == result.n_misses
    assert macro.mae == pytest.approx((2 * 0.75 + 3 * 6) / 5)
    assert macro.rmse == pytest.approx((2 * np.sqrt(0.75) + 3 * 6) / 5)
    assert macro.relative_mae == pytest.approx((2 * 0.75 + 3 * 1.5) / 5)
    assert macro.win_rate == pytest.approx(0.1)
    assert macro.tie_rate == pytest.approx(0.3)


def test_as_of_does_not_read_pending_actuals():
    """Mask exact-time and later releases even if the outcome is unknown."""
    base, candidate = _staggered()
    cutoff = base.available_at.iloc[1]
    expected = forecast.weighted_scores(base, candidate, as_of=cutoff)
    for part in (base, candidate):
        part.loc[part.available_at >= cutoff, "actual"] = np.nan
    observed = forecast.weighted_scores(base, candidate, as_of=cutoff)
    pd.testing.assert_frame_equal(observed, expected)
    assert observed.n.tolist() == [1, 1]
    assert observed.mae.tolist() == [1, 0]
    with pytest.raises(ValueError, match="No published"):
        forecast.weighted_scores(base, as_of=base.available_at.iloc[0])


def test_probabilistic_losses_match_manual_formulas():
    """Compare point, quantile and empirical distributions under one policy."""
    data = pd.DataFrame(
        {"ds": pd.date_range("2025-01-01", periods=5), "y": [2, 3, 6, 8, 12]}
    )
    point = forecast.backtest(
        data, {"base": forecast.seasonal(1)}, horizon=2, windows=1, level=None
    ).assign(prediction=[4, 10])
    values = np.array([[0, 2], [2, 8], [4, 10], [10, 14], [18, 26]])
    samples = pd.concat(
        [
            point.assign(model="paths", sample=i, prediction=v)
            for i, v in enumerate(values)
        ]
    )
    quantiles = pd.concat(
        [
            point.assign(model="q", quantile=q, prediction=v)
            for q, v in zip((0.25, 0.5, 0.75), values[1:4], strict=True)
        ]
    )
    result = forecast.weighted_scores(
        point,
        samples,
        quantiles,
        horizon_weight=(1, 3),
        baseline="base",
        levels=(0.5,),
    ).set_index("model")
    np.testing.assert_allclose(result.mae, 2.5)
    np.testing.assert_allclose(result.rmse, np.sqrt(7))
    np.testing.assert_allclose(result.tie_rate, 1)
    # For 50% intervals [2,10] and [8,14], both outcomes are inside.
    wis = np.average([(4 + 4) / 3, (2 + 3) / 3], weights=[1, 3])
    for model in ("paths", "q"):
        assert result.loc[model, "wis"] == pytest.approx(wis)
        assert result.loc[model, "mql"] == pytest.approx(wis)
    draws = np.abs(values - np.array([8, 12])).mean(axis=0)
    count = len(values)
    distances = np.abs(values[:, None] - values).sum(axis=(0, 1))
    distances = distances / (count * (count - 1))
    crps = np.average(draws - distances / 2, weights=[1, 3])
    assert result.loc["paths", "crps"] == pytest.approx(crps)
    assert result.loc["paths", "brier"] == pytest.approx(
        (2 * 0.6**2 + 3 * 2 * 0.2**2) / 4
    )
    assert result.loc[["base", "q"], "crps"].isna().all()
    assert np.isnan(result.loc["base", "wis"])


def test_independent_runner_per_series_and_origin():
    """Exercise different end dates and use a lead-specific policy."""
    data = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": pd.date_range(start, periods=12),
                    "y": rate * np.arange(12),
                }
            )
            for name, start, rate in (
                ("A", "2025-02-01", 1),
                ("B", "2025-03-01", 3),
            )
        ]
    )
    result = forecast.run_independent(
        data,
        {"last": forecast.seasonal(1), "pair": forecast.seasonal(2)},
        horizon=2,
        windows=2,
        ensemble=False,
        select=False,
        level=None,
    )
    report = forecast.weighted_scores(
        result.backtest,
        by=("unique_id", "origin"),
        horizon_weight=(0, 1),
        baseline="last",
    )
    assert report.n.tolist() == [1] * 8
    assert report.mae.tolist() == [2, 2, 6, 6] * 2
    np.testing.assert_allclose(report.relative_mae, 1)


def test_undefined_ratios_and_zero_priorities():
    """Preserve undefined per-series ratios and exclude zero-weight IDs."""
    base, candidate = _staggered()
    base.loc[base.unique_id == "A", "prediction"] = [1, 2]
    result = forecast.weighted_scores(
        base, candidate, series_average=True, baseline="base"
    )
    assert result.relative_mae.isna().all()
    result = forecast.weighted_scores(
        base, candidate, by=("horizon",), series_weight={"A": 0, "B": 1}
    )
    assert result.n.tolist() == [1, 1]
    assert result.mae.tolist() == [4, 6]


@pytest.mark.parametrize(
    "policy",
    [
        {"series_weight": {"A": -1, "B": 2}},
        {"series_weight": {"A": 1}},
        {"series_weight": {"A": 1, "B": True}},
        {"series_weight": 1},
        {"series_average": 1},
        {"horizon_weight": [1]},
        {"by": ("ds",)},
        {"baseline": "missing"},
        {"levels": (0.8,)},
        {"as_of": True},
    ],
)
def test_invalid_policy(policy):
    """Reject ambiguous weighting and grouping."""
    with pytest.raises(ValueError):
        forecast.weighted_scores(*_staggered(), **policy)


def test_conflicting_and_unpaired_forecasts():
    """Models cannot drop difficult cases or change the comparison basis."""
    base, candidate = _staggered()
    with pytest.raises(ValueError, match="same series"):
        forecast.weighted_scores(
            base, candidate.iloc[1:], horizon_weight=(1, 0)
        )
    with pytest.raises(ValueError, match="actual"):
        forecast.weighted_scores(base, candidate.assign(actual=0.0))
    with pytest.raises(ValueError, match="reference"):
        forecast.weighted_scores(base, candidate.assign(reference=0.0))
    with pytest.raises(ValueError, match="distinct"):
        forecast.weighted_scores(base, base)
    with pytest.raises(ValueError, match="historical"):
        forecast.weighted_scores(base.drop(columns="available_at"))
    with pytest.raises(ValueError, match="train_end"):
        forecast.weighted_scores(base.assign(train_end=base.origin))


def test_ambiguous_index_and_overflow():
    """Only forecast columns determine identity. Reject unsafe arithmetic."""
    base, candidate = _staggered()
    samples = pd.concat(
        [base.assign(sample=index) for index in range(2)]
    ).rename_axis("model")
    samples.attrs["values"] = np.arange(2)
    result = forecast.weighted_scores(samples)
    assert result.crps.item() == pytest.approx(2)
    assert samples.attrs["values"].tolist() == [0, 1]
    with pytest.raises(ValueError, match="range"):
        forecast.weighted_scores(
            base.assign(actual=0.0, prediction=1e-300),
            candidate.assign(actual=0.0, prediction=1e300),
            baseline="base",
        )
    with pytest.raises(ValueError, match="range"):
        forecast.weighted_scores(
            samples.assign(prediction=np.tile([-1e308, 1e308], 3))
        )
