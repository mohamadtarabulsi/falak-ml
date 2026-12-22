# SPDX-License-Identifier: SUL-1.0
"""Replays 2012 bike demand with Falak, Darts and MLForecast models.

Run from the repository root with the UCI Bike Sharing ZIP. See
docs/forecast-bikes.md for the publication schedule and data credit.
"""

import argparse
import pathlib

from historical import _read_counts
import numpy as np
import pandas as pd
import reference_models

from falak_ml import comparison
from falak_ml import forecast
from falak_ml import training

_DAY = pd.Timedelta(1, "D")
_DATES = pd.date_range("2012-01-01", "2012-12-31")


def _data(path: pathlib.Path) -> pd.DataFrame:
    """Loads only dates and counts, assigning a one-day reporting delay."""
    counts = _read_counts(path)
    dates = pd.to_datetime(list(counts)).tz_localize(None)
    return pd.DataFrame(
        {
            "unique_id": "bikes",
            "ds": dates,
            "y": list(counts.values()),
            "available_at": dates + _DAY,
        }
    )


def _check(frame: pd.DataFrame, source: pd.DataFrame) -> None:
    """Checks each origin, outcome and reference against the source data."""
    counts = source.set_index("ds")["y"]
    targets = frame["ds"]
    np.testing.assert_array_equal(frame["origin"], targets)
    np.testing.assert_array_equal(frame["available_at"], targets + _DAY)
    np.testing.assert_array_equal(frame["train_end"], targets - 2 * _DAY)
    np.testing.assert_array_equal(
        frame["n_train"], (targets - counts.index[0]).dt.days - 1
    )
    np.testing.assert_array_equal(frame["bridge"], 1)
    np.testing.assert_array_equal(frame["horizon"], 1)
    np.testing.assert_array_equal(frame["actual"], counts.loc[targets])
    grid = frame.pivot(
        index="ds", columns="model", values="prediction"
    ).sort_index(axis=1)
    np.testing.assert_array_equal(grid.index, _DATES)
    np.testing.assert_array_equal(
        grid.columns,
        ["Darts", "MLForecast", "demand", "direct", "ensemble", "weekly"],
    )
    np.testing.assert_equal(np.isfinite(grid.to_numpy()).all(), True)
    np.testing.assert_array_equal(grid["weekly"], counts.loc[_DATES - 7 * _DAY])
    np.testing.assert_allclose(
        grid["ensemble"], grid.drop(columns="ensemble").mean(axis=1)
    )


def _evaluation(rows: pd.DataFrame, mae: float) -> training.Evaluation:
    """Converts daily forecasts to one held-out prediction per fold."""
    predictions = tuple(
        training.Prediction(
            fold=index,
            row=index,
            decision_time=row.origin.tz_localize("UTC").to_pydatetime(),
            actual=row.actual,
            prediction=row.prediction,
        )
        for index, row in enumerate(rows.sort_values("ds").itertuples())
    )
    return training.Evaluation(
        predictions, len(predictions), "Mean absolute error", mae
    )


def _report(frame: pd.DataFrame) -> None:
    """Reports paired gaps relative to the same-weekday forecast."""
    scores = forecast.scores(frame).set_index("model").sort_values("mae")
    models = {
        name: _evaluation(rows, scores.loc[name, "mae"])
        for name, rows in frame.groupby("model")
    }
    ensemble = frame[frame["model"] == "ensemble"]
    errors = (ensemble["prediction"] - ensemble["actual"]).abs()
    mean = ensemble["actual"].mean()
    print(f"{len(_DATES)} days, mean {mean:.3f} rentals/day")
    print("Model             MAE     WAPE       Gap     95% interval vs weekly")
    for name, score in scores.iterrows():
        result = comparison.paired(
            models[name], models["weekly"], block_size=14
        )
        np.testing.assert_allclose(result.candidate_score, score["mae"])
        np.testing.assert_allclose(result.candidate_score / mean, score["wape"])
        mae, wape = score["mae"], score["wape"]
        print(
            f"{name:12} {mae:8.3f} {wape:8.3%}"
            f" {result.difference:+9.3f} "
            f"[{result.lower:+.3f}, {result.upper:+.3f}]"
        )
    print(f"Ensemble absolute error over 1,000 on {(errors > 1000).sum()} days")
    print("Ensemble MAE minus component MAE and paired 95% intervals")
    for name in scores.index.drop("ensemble"):
        gap = comparison.paired(models["ensemble"], models[name], block_size=14)
        print(
            f"{name:12} {gap.difference:+9.3f} "
            f"[{gap.lower:+.3f}, {gap.upper:+.3f}]"
        )


def main() -> None:
    """Fits all models on identical daily expanding histories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=pathlib.Path)
    parser.add_argument("--predictions", type=pathlib.Path)
    args = parser.parse_args()
    data = _data(args.archive)
    models = {
        "weekly": forecast.seasonal(7),
        "demand": forecast.demand_model(),
        "direct": forecast.regression(strategy="direct"),
        "Darts": reference_models.darts_model(),
        "MLForecast": reference_models.mlforecast_model(),
    }
    frame = forecast.backtest(
        data, models, horizon=1, windows=len(_DATES), ensemble=True, level=None
    )
    _check(frame, data)
    _report(frame)
    if args.predictions:
        frame.to_csv(args.predictions, index=False)


if __name__ == "__main__":
    main()
