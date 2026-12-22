# SPDX-License-Identifier: SUL-1.0
"""Exercise the hourly experiment on local ten-minute fixtures."""

import numpy as np
import pandas as pd
import pytest

from benchmarks import forecast_energy as energy
from falak_ml import forecast


def _readings(days: int = 2) -> pd.DataFrame:
    dates = pd.date_range(
        "2023-12-31 23:50", periods=144 * days + 3, freq="10min"
    )
    return pd.DataFrame(
        {
            "unique_id": "meter",
            "ds": dates,
            "y": np.arange(len(dates), dtype=float),
        }
    )


def test_hourly_grid() -> None:
    """Trim partial days and preserve the sum and release of each hour."""
    data = _readings()
    hours = energy.complete_hours(data)
    assert len(hours) == 48
    assert hours["ds"].iat[0] == pd.Timestamp("2024-01-01")
    assert hours["available_at"].iat[-1] == pd.Timestamp("2024-01-03")
    assert hours["y"].iat[0] == sum(range(1, 7))
    assert hours["y"].sum() == data["y"].iloc[1:-2].sum()


def test_reject_bad_readings() -> None:
    """Fail on missing or incomplete input instead of summing partial hours."""
    data = _readings()
    with pytest.raises(ValueError, match="complete day"):
        energy.complete_hours(data.head(144))
    with pytest.raises(ValueError, match="ten-minute"):
        energy.complete_hours(data.drop(10))
    data.loc[2, "y"] = np.nan
    with pytest.raises(ValueError, match="ten-minute"):
        energy.complete_hours(data)


@pytest.mark.parametrize("field", ["sha256", "license"])
def test_pinned_source(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    """Stop before attempting a download if the catalog entry changes."""
    catalog = forecast.list_datasets()
    catalog.loc[catalog["name"] == "appliances", field] = "changed"
    monkeypatch.setattr(forecast, "list_datasets", lambda: catalog)
    with pytest.raises(ValueError, match="license or SHA"):
        energy.appliances(None, True)


def test_unreleased_hours_cannot_change_predictions() -> None:
    """Revisions at and after midnight must leave that issuance untouched."""
    data = energy.complete_hours(_readings(22))
    candidates = {
        "daily": forecast.seasonal(24),
        "weekly": forecast.seasonal(168),
        "Falak": forecast.seasonal(2),
    }
    rows = energy.evaluate(data, candidates, warmup_days=11, test_days=1)
    assert len(rows) == 4 * 24
    assert rows["reference"].eq(data["y"].iat[-26]).all()
    assert rows["n_calibration"].eq(11 - (rows["horizon"] == 24)).all()
    changed = data.copy()
    changed.loc[data["available_at"] >= rows["origin"].min(), "y"] = -1234.0
    again = energy.evaluate(changed, candidates, warmup_days=11, test_days=1)
    assert not rows["actual"].equals(again["actual"])
    pd.testing.assert_frame_equal(
        rows.drop(columns="actual"), again.drop(columns="actual")
    )


def test_matched_trees() -> None:
    """Check all three actual engines on a nonlinear series with a bridge."""
    pytest.importorskip("darts")
    pytest.importorskip("mlforecast")
    data = energy.complete_hours(_readings(10))
    data["y"] = (
        np.random.default_rng(47)
        .integers(20, 800, size=len(data))
        .astype(float)
    )
    rows = forecast.backtest(
        data,
        energy.models(),
        horizon=24,
        windows=1,
        freq="h",
        level=None,
        ensemble=False,
        select=False,
    )
    points = rows.pivot(index="ds", columns="model", values="prediction")
    assert len(points) == 24
    np.testing.assert_allclose(points["Falak"], points["MLForecast"])
    np.testing.assert_allclose(points["Falak"], points["Darts"])
