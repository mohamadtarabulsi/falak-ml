# SPDX-License-Identifier: SUL-1.0
"""Compare recursive Extra Trees on hourly appliance use at daily cutoffs."""

import argparse
import importlib
from typing import Any

import numpy as np
import pandas as pd
from sklearn import ensemble

from benchmarks import reference_models
from falak_ml import forecast

_SHA = "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a"
_LAGS = (168, 48, 25, 24, 3, 2, 1)
_WARMUP = 28
_TEST = 14


def complete_hours(data: pd.DataFrame) -> pd.DataFrame:
    """Sum six readings per hour on full days of one ten-minute series."""
    dates = pd.DatetimeIndex(data["ds"])
    if (
        data.empty
        or data["unique_id"].nunique(dropna=False) != 1
        or dates[0] != dates[0].floor("10min")
        or not dates.equals(
            pd.date_range(dates[0], periods=len(data), freq="10min")
        )
        or not np.isfinite(data["y"].to_numpy(dtype=float)).all()
    ):
        raise ValueError("Expected one complete series of ten-minute readings.")
    start = dates[0].ceil("D")
    stop = (dates[-1] + np.timedelta64(10, "m")).floor("D")
    if start >= stop:
        raise ValueError("Expected at least one complete day.")
    readings = data.loc[(dates >= start) & (dates < stop), "y"].to_numpy(float)
    hours = pd.date_range(start, stop, freq="h", inclusive="left")
    return pd.DataFrame(
        {
            "unique_id": data["unique_id"].iat[0],
            "ds": hours,
            "y": readings.reshape(-1, 6).sum(axis=1),
            "available_at": hours + np.timedelta64(1, "h"),
        }
    )


def appliances(cache_dir: str | None, offline: bool) -> pd.DataFrame:
    """Check the catalog pin before downloading or verifying a cached copy."""
    entry = forecast.list_datasets().set_index("name").loc["appliances"]
    if entry["license"] != "CC BY 4.0" or entry["sha256"] != _SHA:
        raise ValueError("Unexpected UCI Appliances license or SHA-256.")
    return complete_hours(
        forecast.load_dataset(
            "appliances", cache_dir=cache_dir, offline=offline
        )
    )


def _trees() -> ensemble.ExtraTreesRegressor:
    return ensemble.ExtraTreesRegressor(
        n_estimators=32,
        min_samples_leaf=5,
        max_features=1.0,
        random_state=2026,
        n_jobs=1,
    )


def _darts() -> Any:
    return importlib.import_module("darts.models").SKLearnModel(
        lags=[-lag for lag in _LAGS], model=_trees()
    )


def _mlforecast() -> Any:
    return importlib.import_module("mlforecast").MLForecast(
        models={"trees": _trees()}, freq="h", lags=list(_LAGS), num_threads=1
    )


def models() -> dict[str, Any]:
    """Use the same lag order for all three recursive regression designs."""
    return {
        "daily": forecast.seasonal(24),
        "weekly": forecast.seasonal(168),
        "Falak": forecast.regression(
            _trees(),
            scale=False,
            lags=_LAGS,
            calendar=False,
            windows=(),
            ewm=(),
        ),
        "Darts": reference_models.darts_model(_darts),
        "MLForecast": reference_models.mlforecast_model(_mlforecast),
    }


def evaluate(
    data: pd.DataFrame,
    candidates: dict[str, Any],
    *,
    warmup_days: int = _WARMUP,
    test_days: int = _TEST,
) -> pd.DataFrame:
    """Backtest daily refits, fit lead weights and calibrate every method."""
    run = forecast.run(
        data,
        candidates,
        freq="h",
        horizon=24,
        windows=warmup_days + test_days,
        level=None,
        ensemble=False,
        select=False,
    )
    blend = forecast.blend(
        run, candidates=("Falak", "daily", "weekly"), metric="mae"
    )
    all_rows = pd.concat(
        [run.backtest, blend.backtest], ignore_index=True, join="inner"
    )
    test = all_rows["origin"] >= data["ds"].iloc[-24 * test_days]
    return forecast.intervals(all_rows, all_rows.loc[test], level=0.90)


def main() -> None:
    """Print paired results for the final fourteen complete days."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    rows = evaluate(appliances(args.cache_dir, args.offline), models())
    print(forecast.scores(rows, direction=True).to_string(index=False))
    points = rows.pivot(index="ds", columns="model", values="prediction")
    for name in ("Darts", "MLForecast"):
        gap = (points[name] - points["Falak"]).abs().max()
        print(f"Maximum absolute {name} vs Falak prediction gap: {gap:g} Wh")


if __name__ == "__main__":
    main()
