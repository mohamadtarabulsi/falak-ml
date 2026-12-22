# SPDX-License-Identifier: SUL-1.0
"""Validate paired forecast tests against independent loss calculations."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml.forecast.loss_tests import compare_losses
from falak_ml.forecast.loss_tests import cosine_error
from falak_ml.forecast.loss_tests import paired_losses


def _history(size=50, step=1):
    """Makes two panels of partially overlapping three-step forecasts."""
    origin = pd.date_range("2025-01-01", periods=size, freq=f"{step}D")
    index = np.arange(size)
    gap = np.sin(index / 6) - 0.2
    grid = []
    for lead in (1, 3):
        for key in (1, 2):
            target = origin + np.timedelta64(lead - 1, "D")
            meta = pd.DataFrame(
                {
                    "unique_id": key,
                    "origin": origin,
                    "ds": target,
                    "available_at": target,
                    "horizon": lead,
                    "actual": 0.0,
                    "reference": 1.5,
                }
            )
            grid.extend(
                [
                    meta.assign(model="naive", prediction=2.0),
                    meta.assign(
                        model="candidate", prediction=2.0 + gap * lead / key / 2
                    ),
                ]
            )
    return pd.concat(grid)


@pytest.mark.parametrize("lag", [2, 5, 14])
def test_bartlett_estimates_match_direct_covariance_sums(lag):
    history = _history().sample(frac=1, random_state=6)
    result = compare_losses(history, reference="naive", max_lag=lag)
    for row in result.itertuples():
        gaps = (np.sin(np.arange(50) / 6) - 0.2) * row.horizon * 0.375
        centered = gaps - gaps.mean()
        variance = np.mean(centered**2)
        for offset in range(1, lag + 1):
            covariance = centered[offset:] @ centered[:-offset] / len(gaps)
            variance += 2 * covariance * (1 - offset / (lag + 1))
        error = np.sqrt(variance / len(gaps))
        statistic = gaps.mean() / error
        assert row.status == "ok"
        assert row.overlap == row.horizon - 1
        assert row.n_origins == 50
        assert row.n_series == 2
        assert row.max_lag == lag
        assert row.gap == pytest.approx(gaps.mean())
        assert row.standard_error == pytest.approx(error)
        assert row.statistic == pytest.approx(statistic)
        assert row.p_value == pytest.approx(2 * stats.norm.cdf(-abs(statistic)))
        assert row.lower == pytest.approx(
            gaps.mean() - stats.norm.ppf(0.975) * error
        )
        assert row.upper == pytest.approx(
            gaps.mean() + stats.norm.ppf(0.975) * error
        )


@pytest.mark.parametrize("horizon, dates", [(1, 8), (1, 40), (5, 60)])
def test_false_alarms_stay_near_five_percent(horizon, dates):
    """Shared errors of overlapping forecasts must not look like evidence."""
    rng = np.random.default_rng(0)
    noise = rng.standard_t(4, size=(4000, dates + horizon - 1))
    windows = np.lib.stride_tricks.sliding_window_view(noise, horizon, axis=1)
    alarms = []
    for gaps in windows.mean(axis=2):
        error, degrees = cosine_error(gaps, horizon - 1)
        limit = {2: 4.303, 10: 2.228, 6: 2.447}[degrees]
        alarms.append(abs(gaps.mean()) > limit * error)
    assert 0.03 < np.mean(alarms) < 0.07


def test_automatic_estimates_use_student_values():
    history = _history()
    result = compare_losses(history, reference="naive")
    assert result["max_lag"].isna().all()
    for row in result.itertuples():
        gaps = (np.sin(np.arange(50) / 6) - 0.2) * row.horizon * 0.375
        error, degrees = cosine_error(gaps, row.overlap)
        assert degrees == row.degrees == (12 if row.overlap == 0 else 5)
        assert row.standard_error == pytest.approx(error)
        margin = stats.t.ppf(0.975, degrees) * error
        assert row.lower == pytest.approx(gaps.mean() - margin)
        assert row.upper == pytest.approx(gaps.mean() + margin)
        test = stats.t.sf(abs(gaps.mean()) / error, degrees)
        assert row.p_value == pytest.approx(2 * test)


def test_duplicate_correlated_series_add_no_independent_evidence():
    history = _history(step=4)
    duplicated = pd.concat(
        [history, history.assign(unique_id=history["unique_id"] + 10)]
    )
    original = compare_losses(history, reference="naive", max_lag=0)
    extra = compare_losses(duplicated, reference="naive", max_lag=0)
    assert (extra["n_series"] == 4).all()
    assert (extra["overlap"] == 0).all()
    pd.testing.assert_frame_equal(extra.assign(n_series=2), original)


def test_holm_adjusts_across_candidates_and_horizons_including_ties():
    rows = _history()
    baseline = rows[rows["model"] == "naive"]
    tied = baseline.assign(model="clone")
    other = rows[rows["model"] == "candidate"].copy()
    other["prediction"] += np.where(other["horizon"] == 1, 0.15, 0.35)
    frame = pd.concat([rows, tied, other.assign(model="other")])
    results = compare_losses(frame, reference="naive")
    tied = results[results["model"] == "clone"]
    assert (tied["status"] == "constant").all()
    assert (tied["standard_error"] == 0).all()
    assert (
        tied[["statistic", "p_value", "p_holm", "lower", "upper"]]
        .isna()
        .all()
        .all()
    )
    tested = results.dropna(subset="p_value").sort_values("p_value")
    assert len(tested) == 4
    expected = tested["p_value"].to_numpy() * [6, 5, 4, 3]
    np.testing.assert_allclose(
        tested["p_holm"], np.minimum(1, np.maximum.accumulate(expected))
    )


def test_publication_cutoff_excludes_unreleased_and_noncontiguous_rows():
    history = _history()
    future = (history["ds"] == "2025-01-20") & (history["unique_id"] == 2)
    history.loc[future, "available_at"] = pd.Timestamp("2025-02-01")
    history.loc[future, "actual"] = np.nan
    pairs = paired_losses(history, reference="naive", as_of="2025-02-01")
    assert len(pairs) == 17 * 2
    assert pairs["origin"].max() == pd.Timestamp("2025-01-17")
    truth = history[history["origin"] <= "2025-01-17"]
    pd.testing.assert_frame_equal(
        compare_losses(history, reference="naive", as_of="2025-02-01"),
        compare_losses(truth, reference="naive"),
    )
    with pytest.raises(ValueError, match="complete origin"):
        paired_losses(history, reference="naive", as_of="2025-01-03")


def test_inconsistent_truth_release_or_reference_and_missing_pairs():
    frame = _history(4)
    with pytest.raises(ValueError, match="complete"):
        paired_losses(frame.iloc[1:], reference="naive")
    with pytest.raises(ValueError, match="reference model"):
        paired_losses(frame, reference=1)
    with pytest.raises(ValueError, match="candidate model"):
        paired_losses(frame[frame["model"] == "naive"], reference="naive")
    for name, value, args in [
        ("actual", 1.0, {}),
        ("available_at", pd.Timestamp("2027-01-01"), {"as_of": "2026-01-01"}),
        ("reference", 7, {"metric": "direction"}),
    ]:
        bad = frame.copy()
        bad.iloc[0, bad.columns.get_loc(name)] = value
        with pytest.raises(ValueError, match="Inconsistent"):
            paired_losses(bad, reference="naive", **args)


def test_pairing_handles_late_releases_and_preserves_target_dates():
    frame = _history(2)
    frame.loc[frame["unique_id"] == 2, "available_at"] += np.timedelta64(3, "D")
    pairs = paired_losses(frame, reference="naive", metric="direction")
    assert (pairs["available_at"] == pairs["ds"] + np.timedelta64(3, "D")).all()
    assert pairs["ds"].nunique() == 4
    assert (pairs["gap"] == pairs["loss"] - pairs["reference_loss"]).all()
    assert (pairs["reference_loss"] == 1.0).all()


@pytest.mark.parametrize("metric", ["wis", "pinball", "crps", "brier"])
def test_distribution_losses_count_each_outcome_once(metric):
    base = _history(10)
    base["prediction"] = np.where(base["model"] == "naive", 2.0, 0.0)
    if metric in ("wis", "pinball"):
        predictions = pd.concat(
            [base.assign(quantile=q) for q in (0.1, 0.5, 0.9)]
        )
    else:
        predictions = pd.concat([base.assign(sample=k) for k in range(4)])
    rows = compare_losses(predictions, reference="naive", metric=metric)
    assert len(rows) == 2
    assert (rows["n_origins"] == 10).all()
    assert (rows["status"] == "constant").all()
    np.testing.assert_allclose(rows["gap"], -1 if metric == "pinball" else -2)


def test_pinball_requires_the_same_quantile_grid():
    rows = _history(2)
    rows["quantile"] = np.where(rows["model"] == "naive", 0.1, 0.5)
    with pytest.raises(ValueError, match="identical quantiles"):
        paired_losses(rows, reference="naive", metric="pinball")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"metric": "bad"},
        {"metric": "pinball"},
        {"metric": "brier"},
        {"levels": [0.9]},
        {"max_lag": 1},
        {"max_lag": 25},
        {"max_lag": True},
        {"confidence": True},
        {"confidence": np.nan},
        {"confidence": 0},
        {"confidence": 1},
    ],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        compare_losses(_history(), reference="naive", **kwargs)


def test_minimum_size_and_input_shape():
    with pytest.raises(ValueError, match="8 origins"):
        compare_losses(_history(7), reference="naive")
    with pytest.raises(ValueError, match="historical"):
        compare_losses(None, reference="naive")
    with pytest.raises(ValueError, match="point"):
        paired_losses(_history().assign(sample=0), reference="naive")


def test_unrepresentable_standard_error_has_no_inference():
    rows = _history()
    rows["prediction"] = 0.0
    first = rows["origin"] == rows["origin"].min()
    rows.loc[first & (rows["model"] == "naive"), "prediction"] = 5e-324
    with pytest.raises(ValueError, match="float64 range"):
        compare_losses(rows, reference="naive")


@pytest.mark.skipif(
    np.finfo(np.longdouble).max == np.finfo(float).max,
    reason="Long double is as short as double here",
)
def test_confidence_bounds_overflow_has_no_inference():
    rows = _history(8).assign(prediction=0.0)
    high = rows["origin"] < pd.Timestamp("2025-01-05")
    rows.loc[high & (rows["model"] == "naive"), "prediction"] = 1.75e308
    with pytest.raises(ValueError, match="Inference exceeds float64"):
        compare_losses(
            rows.assign(quantile=0.01),
            reference="naive",
            metric="pinball",
            confidence=0.999,
        )
