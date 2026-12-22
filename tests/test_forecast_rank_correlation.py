# SPDX-License-Identifier: SUL-1.0
"""Daily rank correlations between forecasts and outcomes."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml import forecast


def _rows(
    rng: np.random.Generator, dates: int, horizon: int, skill: float = 0
) -> pd.DataFrame:
    """Scores a slow signal against returns summed over several days."""
    days = pd.date_range("2024-01-01", periods=dates + horizon + 1)
    returns = rng.normal(size=(dates + horizon, 12))
    returns += rng.normal(size=(dates + horizon, 1))
    signal = rng.normal(size=(dates, 12))
    for day in range(1, dates):
        signal[day] = 0.9 * signal[day - 1] + 0.4 * signal[day]
    returns[:dates] += skill * signal
    totals = np.cumsum(np.vstack([np.zeros(12), returns]), axis=0)
    return pd.DataFrame(
        {
            "model": "slow",
            "horizon": horizon,
            "origin": np.repeat(days[:dates], 12),
            "ds": np.repeat(days[horizon - 1 : dates + horizon - 1], 12),
            "unique_id": np.tile(np.arange(12), dates),
            "reference": 1.0,
            "prediction": signal.ravel(),
            "actual": (totals[horizon:] - totals[:-horizon])[:dates].ravel(),
        }
    )


def test_daily_values_match_scipy() -> None:
    """Ties, prices and shuffled rows give the same values as SciPy."""
    rng = np.random.default_rng(3)
    rows = _rows(rng, 20, 1)
    rows["reference"] = rng.choice([-50, 20, 400], len(rows))
    rows["prediction"] = rows["reference"] + rng.integers(-3, 4, len(rows))
    rows["actual"] = rows["reference"] + rng.integers(-9, 9, len(rows))
    result = forecast.rank_correlation(rows.sample(frac=1, random_state=1))
    for row in result.daily.itertuples():
        day = rows[rows["origin"] == row.origin]
        change = day[["prediction", "actual"]].sub(day["reference"], axis=0)
        change = change.div(day["reference"].abs(), axis=0)
        expected = stats.spearmanr(change["prediction"], change["actual"])
        assert row.correlation == pytest.approx(expected.statistic)
        assert row.n_series == 12
    summary = result.summary.iloc[0]
    values = result.daily["correlation"]
    assert summary["correlation"] == pytest.approx(values.mean())
    assert summary["deviation"] == pytest.approx(values.std())
    assert summary["positive"] == (values > 0).mean()


def test_overlapping_forecasts_without_skill_rarely_look_good() -> None:
    """Five-day forecasts from a slow, useless signal stay near 5%."""
    rng = np.random.default_rng(11)
    options = {"target": "change"}
    values = [
        forecast.rank_correlation(_rows(rng, 80, 5), **options)
        .summary["p_value"]
        .item()
        for _ in range(200)
    ]
    assert np.mean(np.array(values) < 0.05) <= 0.1
    skilled = forecast.rank_correlation(_rows(rng, 80, 5, 0.3), **options)
    summary = skilled.summary.iloc[0]
    assert summary["p_holm"] < 0.01
    assert 0 < summary["lower"] < summary["correlation"] < summary["upper"]


def test_constant_forecasts_have_no_order() -> None:
    """A model without an order gets no score, and p-values share a count."""
    rng = np.random.default_rng(5)
    rows = _rows(rng, 30, 1, 0.5)
    flat = rows.assign(model="flat", prediction=0.0)
    late = rows.assign(model="late")
    late = late[late["origin"] >= late["origin"].unique()[25]]
    result = forecast.rank_correlation(
        pd.concat([rows, flat, late]), target="change"
    ).summary.set_index("model")
    assert result.loc["flat", "n_origins"] == 0
    assert np.isnan(result.loc["flat", "correlation"])
    assert result.loc["late", "n_origins"] == 5
    assert np.isfinite(result.loc["late", "correlation"])
    assert result.loc[["flat", "late"], "p_value"].isna().all()
    assert result.loc["slow", "p_holm"] == result.loc["slow", "p_value"]


def test_significance_needs_varied_values_on_enough_dates() -> None:
    """A perfect order never varies, and overlap raises the date count."""
    rows = _rows(np.random.default_rng(5), 30, 3, 0.5)
    perfect = rows.assign(prediction=rows["actual"])
    summary = forecast.rank_correlation(perfect, target="change").summary
    assert summary.loc[0, "correlation"] == pytest.approx(1)
    assert np.isnan(summary.loc[0, "p_value"])
    dates = rows["origin"].unique()
    for count, tested in ((11, False), (12, True)):
        part = rows[rows["origin"].isin(dates[:count])]
        summary = forecast.rank_correlation(part, target="change").summary
        assert np.isfinite(summary.loc[0, "p_value"]) == tested


@pytest.mark.parametrize(
    "changes,options,message",
    (
        ({}, {"target": "price"}, "target"),
        ({}, {"confidence": 1}, "confidence"),
        ({"reference": 0}, {}, "zero"),
        ({"actual": np.nan}, {}, "finite"),
        ({"unique_id": 1}, {}, "one point forecast"),
    ),
)
def test_invalid_inputs(changes: dict, options: dict, message: str) -> None:
    """Checks that unusable rows and options are named.

    Args:
        changes: Replaced columns.
        options: Settings passed to the score.
        message: Expected part of the error.
    """
    rows = _rows(np.random.default_rng(0), 9, 1).assign(**changes)
    with pytest.raises(ValueError, match=message):
        forecast.rank_correlation(rows, **options)


def test_needs_three_series_and_all_columns() -> None:
    """Two series cannot show an order."""
    rows = _rows(np.random.default_rng(0), 9, 1)
    with pytest.raises(ValueError, match="three series"):
        forecast.rank_correlation(rows[rows["unique_id"] < 2])
    with pytest.raises(ValueError, match="actual"):
        forecast.rank_correlation(rows.drop(columns="actual"))
