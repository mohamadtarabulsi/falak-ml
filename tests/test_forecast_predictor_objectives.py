# SPDX-License-Identifier: SUL-1.0
"""Compare weighted forecast choices to independent sales panel reductions."""

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import scoring


def _data():
    source = Path(__file__).parents[1] / "examples" / "daily.csv"
    return pd.read_csv(source, parse_dates=["ds"])


def _loss(rows, point, metric):
    weights = np.take([0, 2, 1], rows.horizon.to_numpy() - 1)
    actual = rows.actual.to_numpy()
    reference = rows.reference.to_numpy()
    misses = np.sign(actual - reference) != np.sign(point - reference)
    if metric == "rmse":
        error = np.sqrt(np.average((point - actual) ** 2, weights=weights))
    else:
        error = np.dot(weights, abs(point - actual)) / np.dot(
            weights, abs(actual)
        )
    return error + 0.05 * np.average(misses, weights=weights)


def _expected_weights(frames, names, metric):
    rows = frames[names[0]]
    matrix = np.column_stack([frames[name].prediction for name in names])
    counts = np.zeros(len(names), dtype=int)
    best = np.inf
    selected = counts
    for _ in range(10):
        trials = counts + np.eye(len(counts), dtype=int)
        points = [matrix @ trial / trial.sum() for trial in trials]
        losses = [_loss(rows, point, metric) for point in points]
        index = np.argmin(losses)
        counts = trials[index]
        if losses[index] < best:
            selected = counts
            best = losses[index]
    return dict(zip(names, selected / selected.sum()))


@pytest.mark.parametrize("metric", ("rmse", "wape"))
def test_weighted_votes_and_saved_forecasts(tmp_path, metric):
    panel = _data()
    past = panel.ds <= panel.ds.max() - pd.Timedelta(3, "D")
    predictor = forecast.Predictor(
        3, metric=metric, horizon_weight=(0, 2, 1), direction_penalty=0.05
    ).fit(panel.loc[past], preset="fast", windows=5, ensemble_size=10)
    validation = predictor.validation_predictions()
    frames = {
        name: frame.reset_index(drop=True)
        for name, frame in validation.groupby("model", sort=False)
    }
    board = predictor.leaderboard()
    assert board.loss.is_monotonic_increasing
    for row in board.itertuples():
        frame = frames[row.model]
        loss = _loss(frame, frame.prediction.to_numpy(), metric)
        assert row.loss == pytest.approx(loss)
    names = predictor.model_names[:-1]
    assert predictor.weights == pytest.approx(
        _expected_weights(frames, names, metric)
    )
    path = tmp_path / "sales"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(restored.leaderboard(), board)
    test = panel.loc[~past]
    pd.testing.assert_frame_equal(
        restored.evaluate(test), predictor.evaluate(test)
    )


@pytest.mark.parametrize("metric", ("rmse", "wape"))
def test_direction_first_in_tuning_and_selection(tmp_path, metric):
    result = forecast.tune_portfolio(
        _data(),
        forecast.Predictor(2, metric=metric, direction=True),
        families=forecast.auto_search(("ridge", "linear"), differences=False),
        windows=2,
        ensemble_windows=2,
        trials=4,
    )
    path = tmp_path / "portfolio"
    result.save(path)
    restored = forecast.PortfolioResult.load(path)
    for table in (restored.validation, restored.predictor.leaderboard()):
        keys = list(zip(table.miss_rate, table[metric]))
        assert keys == sorted(keys)
    if metric == "wape":
        invalid = result.validation.assign(wape=np.nan)
        with pytest.raises(ValueError, match="Missing WAPE"):
            dataclasses.replace(result, validation=invalid).save(
                path, data_only=True
            )
        assert forecast.PortfolioResult.load(path).winners == result.winners


@pytest.mark.parametrize("windows", [1, (2, 1)])
def test_zero_demand_on_scored_lead(windows):
    panel = _data()
    panel.loc[panel.ds == panel.ds.max(), "y"] = 0
    predictor = forecast.Predictor(2, metric="wape", horizon_weight=(0, 1))
    with pytest.raises(ValueError, match="WAPE"):
        predictor.fit(panel, preset="fast", windows=windows)
    ordinary = forecast.Predictor(2, metric="mae", horizon_weight=(0, 1))
    ordinary.fit(panel, preset="fast", windows=windows)
    assert ordinary.leaderboard().wape.isna().all()


def test_unrepresentable_wape_has_a_clear_error():
    rows = pd.DataFrame(
        {
            "model": ["sales"],
            "actual": [np.nextafter(0.0, 1)],
            "prediction": [1e300],
        }
    )
    with pytest.raises(ValueError, match="WAPE exceeded"):
        scoring.scores(rows)
