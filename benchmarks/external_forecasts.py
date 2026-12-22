# SPDX-License-Identifier: SUL-1.0
"""Compares weekly forecasts from MLForecast and Darts on held-out days."""

import datetime
import importlib

import numpy as np
import pandas as pd
from sklearn import linear_model

from falak_ml import comparison
from falak_ml import training
from falak_ml.cv import walkforward


def _demand() -> pd.Series:
    """Makes 40 weeks of daily demand with a repeating weekday pattern."""
    levels = np.tile([55, 48, 50, 52, 61, 80, 73], 40)
    days = pd.date_range("2025-01-06", periods=len(levels), freq="D", name="ds")
    noise = np.random.default_rng(42).normal(0, 3, len(days))
    return pd.Series(levels + noise, index=days, name="y")


def _forecast(history: pd.Series, horizon: int) -> tuple[pd.Series, pd.Series]:
    """Fits both models on the same history and predicts the entire horizon."""
    darts = importlib.import_module("darts")
    models = importlib.import_module("darts.models")
    mlforecast = importlib.import_module("mlforecast")
    ridge = mlforecast.MLForecast(
        models={"ridge": linear_model.Ridge(alpha=1.0)},
        freq="D",
        lags=[1, 7, 14],
    )
    ridge.fit(history.reset_index().assign(unique_id="store"))
    candidate = ridge.predict(h=horizon).set_index("ds")["ridge"]

    seasonal = models.NaiveSeasonal(K=7)
    seasonal.fit(darts.TimeSeries.from_series(history))
    benchmark = seasonal.predict(horizon).to_series()
    return candidate, benchmark


def _evaluation(rows: list[training.Prediction]) -> training.Evaluation:
    """Packages one model's held-out predictions for paired scoring."""
    return training.Evaluation(
        predictions=tuple(rows),
        folds=len({row.fold for row in rows}),
        metric="Mean absolute error",
        score=training.score(rows, "regression"),
    )


def compare(demand: pd.Series) -> comparison.PairedComparison:
    """Scores daily forecasts issued on Mondays at midnight UTC.

    Args:
        demand: Complete daily series named y, with a timezone-naive date
            index named ds starting on a Monday. Each day's outcome becomes
            available at 20:00 UTC that day.

    Returns:
        MLForecast Ridge minus Darts seasonal naive, in daily demand units.

    Raises:
        ValueError: Invalid daily data or mismatched forecast dates.
    """
    dates = demand.index
    if (
        len(demand) < 16 * 7
        or len(demand) % 7
        or dates[0].weekday() != 0
        or not dates.equals(pd.date_range(dates[0].date(), periods=len(dates)))
        or not np.isfinite(demand).all()
    ):
        raise ValueError("Expected at least 16 complete Monday-to-Sunday weeks")
    days = demand.index.tz_localize("UTC").to_pydatetime()
    origins = [day - datetime.timedelta(days=day.weekday()) for day in days]
    published = [day + datetime.timedelta(hours=20) for day in days]
    week = datetime.timedelta(weeks=1)
    splitter = walkforward.WalkForwardSplitter(
        train_window=12 * week, test_window=week, step=week, mode="expanding"
    )

    ridge_rows = []
    seasonal_rows = []
    for fold in splitter.split(origins, label_ends=published):
        history = demand.iloc[list(fold.train_indices)]
        test = fold.test_indices
        ridge, seasonal = _forecast(history, len(test))
        for estimates, rows in ((ridge, ridge_rows), (seasonal, seasonal_rows)):
            if not estimates.index.equals(demand.index[list(test)]):
                raise ValueError("Forecast dates differ from held-out dates")
            for row, estimate in zip(test, estimates, strict=True):
                rows.append(
                    training.Prediction(
                        fold=fold.fold_id,
                        row=row,
                        decision_time=origins[row],
                        actual=float(demand.iloc[row]),
                        prediction=float(estimate),
                    )
                )
    # Resample pairs of adjacent forecast weeks, keeping all horizons together.
    return comparison.paired(
        _evaluation(ridge_rows), _evaluation(seasonal_rows), block_size=2
    )


def main() -> None:
    """Prints the paired mean absolute errors and their difference."""
    result = compare(_demand())
    print(f"{result.observations} held-out days, {result.timestamps} origins")
    print(f"MLForecast Ridge MAE       {result.candidate_score:.3f}")
    print(f"Darts seasonal naive MAE   {result.benchmark_score:.3f}")
    print(f"Paired MAE difference      {result.difference:+.3f}")
    print(
        f"Approximate 95% interval   [{result.lower:+.3f}, {result.upper:+.3f}]"
    )


if __name__ == "__main__":
    main()
