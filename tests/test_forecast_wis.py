# SPDX-License-Identifier: SUL-1.0
"""Check weighted interval scores against quantile loss identities."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.dates import date_scores
from falak_ml.forecast.wis import interval_scores


def _quantiles() -> pd.DataFrame:
    """Produces five quantiles for three outcomes below, in and above."""
    forecasts = pd.DataFrame(
        {"prediction": [0, 1, 2, 3, 4], "quantile": [0.1, 0.25, 0.5, 0.75, 0.9]}
    )
    stamp = pd.Timestamp("2025-01-01")
    return pd.concat(
        [
            forecasts.assign(
                unique_id=key,
                origin=stamp,
                ds=stamp,
                available_at=stamp,
                horizon=1,
                actual=actual,
                model="a",
            )
            for key, actual in enumerate([-1, 2, 6])
        ]
    )


def test_components_match_hand_calculated_distances():
    rows = interval_scores(_quantiles().sample(frac=1, random_state=2))
    np.testing.assert_allclose(rows["median"], 2.0)
    np.testing.assert_allclose(rows["dispersion"], 0.4 / 1.5)
    np.testing.assert_allclose(rows["overprediction"], [2.5 / 1.5, 0, 0])
    np.testing.assert_allclose(rows["underprediction"], [0, 0, 4 / 1.5])
    np.testing.assert_allclose(rows["wis"], np.array([2.9, 0.4, 4.4]) / 1.5)


def test_two_intervals_equal_twice_the_mean_pinball_loss():
    frame = _quantiles()
    rows = interval_scores(frame, levels=(0.8, 0.5))
    expected = date_scores(frame).groupby("unique_id")["pinball"].mean() * 2
    np.testing.assert_allclose(rows["wis"], expected)
    np.testing.assert_allclose(
        rows["wis"],
        rows[["dispersion", "overprediction", "underprediction"]].sum(axis=1),
    )


def test_samples_with_different_counts_and_one_interpolated_median():
    rows = _quantiles().drop(columns="quantile")
    uniform = rows.assign(sample=rows["prediction"])
    pair = rows.loc[rows["prediction"].isin([0, 4])].assign(
        sample=lambda x: x["prediction"] // 4, model="b"
    )
    scores = interval_scores(pd.concat([uniform, pair]), levels=[0.5])
    expected = interval_scores(_quantiles(), levels=[0.5])
    assert len(scores) == 6
    for _, model in scores.groupby("model"):
        np.testing.assert_allclose(model["wis"], expected["wis"])


def test_point_mass_has_absolute_error_for_any_collection_of_levels():
    frame = _quantiles().assign(prediction=2)
    expected = np.array([3.0, 0, 4])
    for levels in ([0.5], [0.5, 0.8]):
        np.testing.assert_allclose(
            interval_scores(frame, levels=levels)["wis"], expected
        )


@pytest.mark.parametrize("levels", [None, [1], [0.8, 0.8], [1e-14], [0.6]])
def test_levels_must_be_distinct_representable_and_available(levels):
    with pytest.raises(ValueError):
        interval_scores(_quantiles(), levels=levels)


def test_ambiguous_endpoints_are_rejected():
    frame = _quantiles()
    frame["quantile"] = frame["quantile"].replace(0.25, 0.1 + 1e-13)
    with pytest.raises(ValueError, match="unique interval endpoints"):
        interval_scores(frame)


def test_overflow_is_a_clear_error():
    with pytest.raises(ValueError, match="float64"):
        interval_scores(_quantiles().assign(actual=1e308, prediction=-1e308))
