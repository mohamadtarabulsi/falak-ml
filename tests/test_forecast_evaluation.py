# SPDX-License-Identifier: SUL-1.0
"""Verifies paired horizon weighting and rolling seasonal denominators."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.evaluation import evaluate


def _data():
    return pd.DataFrame(
        {"ds": pd.date_range("2025-01-01", periods=5), "y": [2, 3, 6, 8, 12]}
    )


def _points():
    return forecast.backtest(
        _data(),
        {"base": forecast.seasonal(1)},
        horizon=2,
        windows=1,
        level=None,
    ).assign(prediction=[4, 10])


def _quantiles():
    return pd.concat(
        [
            _points().assign(model="q", quantile=level, prediction=values)
            for level, values in [
                (0.75, [10, 14]),
                (0.5, [4, 10]),
                (0.25, [2, 8]),
            ]
        ]
    )


def _samples():
    return pd.concat(
        [
            _points().assign(model="paths", sample=index, prediction=values)
            for index, values in enumerate(
                [[0, 2], [2, 8], [4, 10], [10, 14], [18, 26]]
            )
        ]
    )


def test_weighted_errors_use_medians_and_matched_quantile_grid():
    """Checks all metrics by hand on nonuniform weights and a rising target."""
    result = evaluate(
        _points().iloc[::-1],
        _samples(),
        _quantiles(),
        history=_data(),
        horizon_weight=(1, 3),
    ).set_index("model")
    assert set(result.index) == {"base", "paths", "q"}
    expected = {
        "mae": 2.5,
        "rmse": np.sqrt(7),
        "wape": 2.5 / 11,
        "bias": -2.5,
        "smape": 50 * (4 / 12 + 3 * 2 / 22),
        "n": 2,
        "n_misses": 1,
        "miss_rate": 0.25,
        "direction_accuracy": 0.75,
        "rmsle": np.sqrt((np.log(5 / 9) ** 2 + 3 * np.log(11 / 13) ** 2) / 4),
        "mase": 1.25,
        "rmsse": np.sqrt(7 / 5),
        "n_unscaled": 0,
    }
    for name, value in expected.items():
        np.testing.assert_allclose(result[name], value)
    for name, value in {
        "mql": 23 / 12,
        "wql": 23 / 132,
        "sql": 23 / 24,
    }.items():
        np.testing.assert_allclose(result.loc[["paths", "q"], name], value)
        assert np.isnan(result.loc["base", name])


def test_paths_default_to_deciles_and_median():
    """Linear interpolation maps five draws to the 10th and 90th percentiles."""
    result = evaluate(_samples()).iloc[0]
    # On the first date the empirical quantiles are 0.8, 4 and 14.8.
    # On the second date they are 4.4, 10 and 21.2.
    assert result.mql == pytest.approx((0.72 + 2 + 0.68 + 0.76 + 1 + 0.92) / 3)


def test_volume_pools_series_and_scaled_errors_weight_them_equally():
    first = _points().assign(unique_id=1)
    second = _points().assign(
        unique_id=2, prediction=[80, 120], actual=[80, 120], reference=60
    )
    rows = pd.concat([second, first])
    history = pd.concat(
        [
            _data().assign(unique_id=1),
            _data().assign(unique_id=2, y=_data().y * 10),
        ]
    )
    pooled = evaluate(rows, history=history, seasonal_period=2).iloc[0]
    assert pooled.wape == pytest.approx(6 / 220)
    assert pooled.mase == pytest.approx(6 / 4 / 4)
    assert pooled.rmsse == pytest.approx(np.sqrt(20 / 4) / 4)
    per_id = evaluate(rows, by=("unique_id",))
    np.testing.assert_allclose(per_id.wape, [0.3, 0])
    assert "mase" not in per_id
    by_lead = evaluate(rows, by=("horizon",), horizon_weight=[0, 100])
    assert by_lead.horizon.tolist() == [2]
    assert by_lead.n.tolist() == [2]
    assert by_lead.mae.tolist() == [1]


def test_late_publication_blocks_all_series_until_next_origin():
    """A late observation blocks an on-time observation in another series."""
    data = _data().assign(y=[0, 2, 4, 8, 16])
    data["available_at"] = data["ds"]
    data.loc[2, "available_at"] = data.ds.iloc[3]
    other = data.assign(unique_id="b", available_at=data["ds"])
    both = pd.concat([data.assign(unique_id="a"), other])
    # A label released at the first origin is not yet usable there.
    rows = forecast.backtest(
        both, {"last": forecast.seasonal(1)}, horizon=1, windows=2, level=None
    )
    assert set(rows.reference) == {2, 8}
    scores = evaluate(rows, history=both, by=("unique_id",))
    np.testing.assert_allclose(scores.mase, [(6 / 2 + 8 / (8 / 3)) / 2] * 2)
    # Replacing a blocked value changes no scale at the first origin.
    altered = both.copy()
    altered.loc[altered["ds"] == data.ds.iloc[2], "y"] = 10000
    first = rows.loc[rows.origin == rows.origin.min()]
    assert evaluate(first, history=altered).mase.item() == 3


def test_zero_or_undefined_scales_keep_the_whole_group():
    quantiles = _quantiles().assign(actual=0)
    result = evaluate(quantiles, history=_data().iloc[:3], seasonal_period=3)
    assert result[["wape", "wql", "mase", "rmsse", "sql"]].isna().all().all()
    assert result.n_unscaled.item() == 2
    assert result.mae.item() == 7
    negative = evaluate(
        _points().assign(prediction=[-1, 6]),
        history=_data().iloc[:2].assign(y=3),
    )
    assert np.isnan(negative.rmsle.item())
    assert np.isnan(negative.mase.item())
    assert negative.n_unscaled.item() == 2
    assert negative.miss_rate.item() == 1


def test_does_not_discard_only_the_earliest_unscaled_origin():
    rows = forecast.backtest(
        _data(),
        {"last": forecast.seasonal(1)},
        horizon=1,
        windows=4,
        level=None,
    )
    result = evaluate(rows, history=_data())
    assert result.n_unscaled.item() == 1
    assert np.isnan(result.mase.item())
    assert result.mae.item() == 2.5


@pytest.mark.parametrize("weights", [(1,), (0, 0), (1, -1), (1, np.inf)])
def test_invalid_weights(weights):
    with pytest.raises(ValueError, match="weight"):
        evaluate(_points(), horizon_weight=weights)


def test_refuses_misaligned_or_partial_grid_even_at_zero_weight():
    rows = _points()
    with pytest.raises(ValueError, match="complete"):
        evaluate(
            rows, _quantiles().query("horizon == 1"), horizon_weight=(1, 0)
        )
    with pytest.raises(ValueError, match="without gaps"):
        evaluate(rows.iloc[1:])
    with pytest.raises(ValueError, match="Inconsistent outcomes"):
        evaluate(rows, _quantiles().assign(actual=7))
    with pytest.raises(ValueError, match="Inconsistent reference"):
        evaluate(rows.assign(reference=[1, 2]))
    with pytest.raises(ValueError, match="distinct model"):
        evaluate(rows, rows)
    with pytest.raises(ValueError, match="reference"):
        evaluate(rows.drop(columns="reference"))
    with pytest.raises(ValueError, match="Group by"):
        evaluate(rows, by=("model",))


def test_history_must_match_overlapping_targets_and_publication_dates():
    rows = _points()
    with pytest.raises(ValueError, match="same series"):
        evaluate(rows, history=_data().assign(unique_id="other"))
    with pytest.raises(ValueError, match="release"):
        evaluate(rows, history=_data().assign(available_at=_data().ds))
    with pytest.raises(ValueError, match="outcomes"):
        evaluate(rows, history=_data().assign(y=1))


def test_incomparable_distribution_levels_and_crossing_quantiles():
    quantiles = _quantiles()
    with pytest.raises(ValueError, match="0.5"):
        evaluate(quantiles[quantiles["quantile"] != 0.5])
    fewer = quantiles[quantiles["quantile"] == 0.5].assign(model="median")
    with pytest.raises(ValueError, match="share"):
        evaluate(quantiles, fewer)
    with pytest.raises(ValueError, match="share"):
        evaluate(pd.concat([quantiles, fewer]))
    with pytest.raises(ValueError, match="nondecreasing"):
        evaluate(quantiles.assign(prediction=-quantiles.prediction))


def test_unrepresentable_error_raises_instead_of_returning_infinity():
    rows = _points().assign(actual=1e308, prediction=-1e308)
    with pytest.raises(ValueError, match="overflow|range"):
        evaluate(rows)


def test_history_release_mismatch_at_zero_weight_is_still_invalid():
    history = _data()
    history["available_at"] = history.ds
    points = _points().assign(available_at=lambda row: row.ds)
    history.loc[3, "available_at"] = history.ds.iloc[4]
    with pytest.raises(ValueError, match="release"):
        evaluate(points, history=history, horizon_weight=[0, 1])


def test_gap_blocks_later_releases_in_a_single_series():
    data = _data().assign(y=[1, 2, 4, 100, 8])
    data["available_at"] = data.ds
    data.loc[2, "available_at"] = data.ds.iloc[4]
    points = forecast.backtest(
        data, {"last": forecast.seasonal(1)}, horizon=1, windows=1, level=None
    )
    assert points.reference.item() == 2
    assert evaluate(points, history=data).mase.item() == 6
