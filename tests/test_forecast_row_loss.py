# SPDX-License-Identifier: SUL-1.0
"""Rank, blend, save and replay predictors under losses computed by row."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_DATES = pd.date_range("2025-01-01", periods=70)


def _data():
    """Makes a small and a large series with the same weekly shape."""
    rng = np.random.default_rng(3)
    shape = 10 + 3 * np.sin(np.arange(70) * 2 * np.pi / 7)
    frames = [
        pd.DataFrame(
            {
                "ds": _DATES,
                "unique_id": name,
                "y": size * (shape + rng.normal(size=70)),
            }
        )
        for name, size in (("small", 1.0), ("large", 50.0))
    ]
    return pd.concat(frames, ignore_index=True)


def _shortage(rows):
    """Counts only the units a forecast fell short by."""
    return (rows["actual"] - rows["prediction"]).clip(lower=0)


_MODELS = {
    "last": forecast.seasonal(1),
    "weekly": forecast.seasonal(7),
    "theta": forecast.auto_theta(period=7),
}


def _fit(metric, **options):
    data = _data()
    train, test = data[data.ds < _DATES[-7]], data[data.ds >= _DATES[-7]]
    predictor = forecast.Predictor(7, metric=metric, **options)
    return predictor.fit(train, _MODELS, windows=3), train, test


def _expected(metric, rows, train):
    """Recomputes each metric from its definition."""
    error = (rows.prediction - rows.actual).to_numpy()
    if metric == "mape":
        return 100 * np.mean(np.abs(error / rows.actual))
    if metric == "rmsle":
        ratio = np.log1p(rows.prediction) - np.log1p(rows.actual)
        return np.sqrt(np.mean(ratio**2))
    if metric == "wcd":
        table = rows.assign(error=error).pivot(
            index=["unique_id", "origin"], columns="horizon", values="error"
        )
        return np.abs(np.cumsum(table.to_numpy(), axis=1)).mean()
    change = train.pivot(index="ds", columns="unique_id", values="y").diff(7)
    if metric == "mase":
        scale = rows.unique_id.map(change.abs().mean())
        return np.mean(np.abs(error / scale))
    scale = rows.unique_id.map((change**2).mean() ** 0.5)
    return np.sqrt(np.mean((error / scale) ** 2))


@pytest.mark.parametrize("metric", ["mape", "mase", "rmsse", "rmsle", "wcd"])
def test_scores_follow_their_definitions(metric, tmp_path):
    predictor, train, test = _fit(metric)
    board = predictor.leaderboard()
    assert board[metric].is_monotonic_increasing
    rows = predictor.validation_predictions()
    for name, group in rows.groupby("model"):
        score = board.set_index("model").at[name, metric]
        assert score == pytest.approx(_expected(metric, group, train))
    later = predictor.evaluate(test)
    predictor.save(tmp_path / "model.falak", data_only=True)
    loaded = forecast.Predictor.load(tmp_path / "model.falak")
    pd.testing.assert_frame_equal(loaded.leaderboard(), board)
    pd.testing.assert_frame_equal(loaded.evaluate(test), later)
    joint = forecast.predictor_leaderboard(loaded, test)
    assert joint[f"test_{metric}"].tolist() == later[metric].tolist()


def test_scaled_errors_match_evaluate():
    predictor, _, test = _fit("mase")
    board = predictor.evaluate(test).set_index("model")
    rows = pd.concat(
        predictor.predict(model=name)
        .assign(model=name)
        .merge(test.rename(columns={"y": "actual"}))
        for name in _MODELS
    )
    rows["available_at"] = (
        rows["ds"] + pd.Timedelta(1, "D") - pd.Timedelta(1, "ns")
    )
    reference = forecast.evaluate(
        rows, history=_data(), seasonal_period=7
    ).set_index("model")
    for name in _MODELS:
        assert board.at[name, "mase"] == pytest.approx(
            reference.at[name, "mase"]
        )


def test_own_function_changes_the_winner(tmp_path):
    predictor, _, test = _fit(_shortage)
    board = predictor.leaderboard()
    rows = predictor.validation_predictions()
    expected = rows.assign(loss=_shortage(rows)).groupby("model").loss.mean()
    np.testing.assert_allclose(board.loss, expected[board.model])
    assert board.loss.is_monotonic_increasing
    # The blend is chosen by the same loss, so it is at least as good.
    assert board.set_index("model").loss["ensemble"] == board.loss.min()
    with pytest.raises(ValueError):
        predictor.save(tmp_path / "model.falak", data_only=True)
    predictor.save(tmp_path / "model.falak")
    loaded = forecast.Predictor.load(tmp_path / "model.falak", trusted=True)
    pd.testing.assert_frame_equal(
        loaded.evaluate(test), predictor.evaluate(test)
    )


def test_direction_and_lead_weights_apply():
    weights = [3, 1, 1, 1, 1, 1, 0]
    predictor, _, _ = _fit(
        _shortage, direction_penalty=2, horizon_weight=weights
    )
    board = predictor.leaderboard().set_index("model")
    rows = predictor.validation_predictions()
    rows = rows[rows.model == "weekly"]
    lead = np.array(weights)[rows.horizon - 1]
    wrong = np.sign(rows.prediction - rows.reference) != np.sign(
        rows.actual - rows.reference
    )
    expected = np.average(_shortage(rows) + 2 * wrong, weights=lead)
    assert board.at["weekly", "loss"] == pytest.approx(expected)


def test_flat_series_do_not_count():
    data = _data()
    flat = data[data.unique_id == "small"].assign(unique_id="flat", y=5.0)
    both = pd.concat([data, flat], ignore_index=True)
    scores = [
        forecast.Predictor(7, metric="mase")
        .fit(source, {"last": _MODELS["last"]}, windows=2)
        .leaderboard()
        .mase.iloc[0]
        for source in (data, both)
    ]
    assert scores[0] == scores[1]
    with pytest.raises(ValueError, match="changes over a season"):
        forecast.Predictor(7, metric="mase").fit(flat, _MODELS, windows=2)


def test_metric_period_and_tuning():
    predictor, _, _ = _fit("rmsse", metric_period=1)
    weekly, _, _ = _fit("rmsse")
    assert (predictor.leaderboard().rmsse != weekly.leaderboard().rmsse).all()
    result = forecast.tune_predictor(
        _data(), forecast.Predictor(7, metric="mase"), trials=2, windows=2
    )
    assert result.predictor.leaderboard().mase.notna().all()


def test_rejects_undefined_metrics():
    with pytest.raises(ValueError, match="or a function"):
        forecast.Predictor(7, metric="unknown")
    with pytest.raises(ValueError, match="applies to mase and rmsse"):
        forecast.Predictor(7, metric="mae", metric_period=7)
    zeros = _data().assign(y=lambda rows: rows.y.where(rows.ds.dt.day != 1, 0))
    with pytest.raises(ValueError, match="nonzero targets"):
        forecast.Predictor(7, metric="mape").fit(zeros, _MODELS, windows=6)
    with pytest.raises(ValueError, match="nonnegative targets"):
        forecast.Predictor(7, metric="rmsle").fit(
            _data().assign(y=lambda rows: -rows.y), _MODELS, windows=2
        )


def test_ranks_distribution_medians():
    models = {
        "last": forecast.baseline_quantiles(quantiles=(0.1, 0.5, 0.9)),
        "weekly": forecast.npts_quantiles(period=7, quantiles=(0.1, 0.5, 0.9)),
    }
    result = forecast.Predictor(7, metric="mase").fit_quantiles(
        _data(), models, windows=2, rank_by="point", ensemble=False
    )
    assert result.leaderboard.mase.is_monotonic_increasing


@pytest.mark.parametrize(
    ("result", "found"),
    [
        (lambda rows: 1.5, "1.5"),
        (lambda rows: None, "None"),
        (lambda rows: _shortage(rows).iloc[1:], r"shape \(41,\)"),
        (lambda rows: _shortage(rows).to_frame(), r"shape \(42, 1\)"),
    ],
)
def test_names_the_shape_a_function_should_return(result, found):
    """Covers an average, a forgotten return, a lost row and a table."""
    message = rf"one number per row: loss gave {found}.*shape \(42,\)"
    with pytest.raises(ValueError, match=message):
        _fit(result)
    predictor, _, _ = _fit("mae")
    message = message.replace("loss", "cost")
    with pytest.raises(ValueError, match=message):
        forecast.predictor_leaderboard(
            predictor, extra_metrics={"cost": result}
        )
