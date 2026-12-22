# SPDX-License-Identifier: SUL-1.0
"""Rank, blend, save and replay predictors under losses computed by row."""

import functools
from pathlib import Path
import re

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


def _newcomers():
    """Adds two series the predictor never saw, with their own seasons."""
    data = _data()
    size = data["unique_id"].map({"small": 9.0, "large": 0.2})
    offset = 5 * np.sin(np.arange(len(data)) * 2 * np.pi / 5)
    data = data.assign(y=size * data["y"] + offset)
    data["unique_id"] = "new_" + data["unique_id"]
    # They need not start together.
    return data.iloc[9:].reset_index(drop=True)


def _check_board(board, metric, rows, past):
    """Compares every score with the definition."""
    scores = board.set_index("model")[metric]
    for name, group in rows.groupby("model"):
        expected = _expected(metric, group, past)
        assert scores[name] == pytest.approx(expected)


@pytest.mark.parametrize("metric", ["mase", "rmsse"])
def test_transfer_keeps_old_scales_and_adds_new_ones(metric, tmp_path):
    source, train, test = _fit(metric)
    data = _newcomers()
    last = data["ds"] >= _DATES[-7]
    moved = source.transfer(data[~last])
    pd.testing.assert_frame_equal(moved.leaderboard(), source.leaderboard())
    later = moved.evaluate(data[last])
    rows = source.panel_predictions(data, windows=1)
    _check_board(later, metric, rows, data[~last])
    moved.save(tmp_path / "moved.falak", data_only=True)
    loaded = forecast.Predictor.load(tmp_path / "moved.falak")
    with forecast.PredictorStore(tmp_path / "moved.falak") as store:
        for opened in (loaded, store):
            pd.testing.assert_frame_equal(
                opened.fit_summary(), source.fit_summary()
            )
            pd.testing.assert_frame_equal(opened.evaluate(data[last]), later)
    # The same task through the panel. A replaced history of a fitted series
    # must not change its scale.
    alone = source.evaluate_panel(data, windows=1)
    pd.testing.assert_frame_equal(alone, later)
    larger = _data().assign(y=lambda rows: 3 * rows["y"])
    everything = pd.concat([larger, data], ignore_index=True)
    past = pd.concat([train, data[~last]], ignore_index=True)
    rows = source.panel_predictions(everything, windows=1)
    _check_board(source.evaluate_panel(everything), metric, rows, past)
    pd.testing.assert_frame_equal(
        source.evaluate_panel(_data()), source.evaluate(test)
    )


@pytest.mark.parametrize("metric", ["mase", "rmsse"])
def test_new_panels_are_scaled_by_their_first_context(metric, tmp_path):
    """Outcomes of the scored windows never change the scale of a panel."""
    source, _, _ = _fit(metric)
    data = _newcomers()
    late = data.assign(ds=data["ds"] + pd.Timedelta(7, "D"))
    rows = source.panel_predictions(late, windows=2)
    context = late[late["ds"] < rows["origin"].min()]
    board = source.evaluate_panel(late, windows=2)
    _check_board(board, metric, rows, context)
    adapted = forecast.adapt_predictor(source, late, windows=2)
    rows = adapted.validation_predictions()
    assert rows["unique_id"].str.startswith("new_").all()
    # Like fit, it measures the seasonal change on all rows it was given.
    _check_board(adapted.leaderboard(), metric, rows, late)
    adapted.save(tmp_path / "adapted.falak", data_only=True)
    loaded = forecast.Predictor.load(tmp_path / "adapted.falak")
    pd.testing.assert_frame_equal(loaded.leaderboard(), adapted.leaderboard())
    assert loaded.weights == adapted.weights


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


def test_direction_with_a_band_for_small_moves():
    """Checks the function in docs/predictor-objectives.md by hand."""
    guide = Path(__file__).parents[1] / "docs" / "predictor-objectives.md"
    code = re.search(
        r"def wrong_direction.*?\n\n\n", guide.read_text("utf-8"), re.DOTALL
    )
    names = {"np": np}
    exec(code[0], names)  # pylint: disable=exec-used
    wrong = names["wrong_direction"]
    rows = pd.DataFrame(
        [
            (100, 101, 99, False),  # Both moves are too small to count.
            (100, 102, 100, False),  # Exactly at the band is unchanged.
            (100, 103, 101, True),
            (100, 103, 97, True),
            (100, 103, 110, False),
            (-50, -52, -50.5, True),
            (0, 0.1, 0, True),
        ],
        columns=["reference", "actual", "prediction", "wrong"],
    )
    assert wrong(rows).tolist() == rows["wrong"].tolist()
    predictor, _, _ = _fit(functools.partial(wrong, band=0))
    board = predictor.leaderboard().set_index("model")
    exact = _fit("mae", direction=True)[0].leaderboard().set_index("model")
    for name in _MODELS:
        assert board.loss[name] == pytest.approx(exact.miss_rate[name])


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


def _stock_error(rows):
    """Tracks the running total of errors within each forecast window."""
    error = rows["prediction"] - rows["actual"]
    return error.groupby([rows["unique_id"], rows["origin"]]).cumsum().abs()


def _drifting(*errors):
    """Builds a model that misses a level of ten by the given amounts."""

    def model(history, future, *, freq):
        del history, freq
        lead = future.groupby("unique_id").cumcount().to_numpy()
        return future.assign(prediction=10.0 + np.array(errors)[lead])

    return model


_LEVEL = pd.DataFrame({"ds": _DATES[:20], "y": 10.0})
_DRIFTS = {"short": _drifting(-2, -2, 0), "even": _drifting(0, 0, 1)}


@pytest.mark.parametrize("metric", ["wcd", _stock_error])
def test_running_totals_see_leads_without_weight(metric):
    """Counts the stock missing on day three from errors on earlier days."""
    column = metric if metric == "wcd" else "loss"
    for start in (0, 1e-12):
        predictor = forecast.Predictor(
            3, metric=metric, horizon_weight=(start, start, 1)
        ).fit(_LEVEL[:-3], _DRIFTS, windows=2)
        board = predictor.leaderboard().set_index("model")[column]
        assert board[["short", "even"]].tolist() == pytest.approx([4, 1])
        # One vote for "short" and four for "even" cancel on day three.
        assert predictor.weights == {"short": 0.2, "even": 0.8}
        assert board["ensemble"] == pytest.approx(0, abs=1e-9)
        later = predictor.evaluate(_LEVEL[-3:]).set_index("model")[column]
        assert later[["short", "even"]].tolist() == pytest.approx([4, 1])


def test_extra_metrics_see_leads_without_weight():
    predictor = forecast.Predictor(
        3, metric="mae", horizon_weight=(0, 0, 1)
    ).fit(_LEVEL[:-3], _DRIFTS, windows=2)
    board = forecast.predictor_leaderboard(
        predictor, _LEVEL[-3:], extra_metrics={"stock": _stock_error}
    ).set_index("model")
    for column in ("validation_stock", "test_stock"):
        assert board.loc[["short", "even"], column].tolist() == [4, 1]
    # A built-in error by row still leaves these leads out.
    assert board.validation_mae[["short", "even"]].tolist() == [0, 1]


@pytest.mark.parametrize("empty", [False, True])
def test_undefined_losses_only_matter_on_leads_that_count(empty):
    """Divides by a target of zero on the last day of every window."""
    data = _LEVEL[:18].assign(y=[5.0, 10.0, 0.0] * 6)

    def percent(rows):
        ratio = (rows["prediction"] / rows["actual"] - 1).abs()
        if not empty:
            return ratio
        return ratio.astype("Float64").where(rows["actual"] != 0)

    board = (
        forecast.Predictor(3, metric=percent, horizon_weight=(1, 1, 0))
        .fit(data, {"last": forecast.seasonal(1)}, windows=2)
        .leaderboard()
    )
    # The forecast is always zero, which is 100% below both targets.
    assert board["loss"].tolist() == [1, 1]
    with pytest.raises(ValueError, match="finite loss|numeric loss"):
        forecast.Predictor(3, metric=percent).fit(
            data, {"last": forecast.seasonal(1)}, windows=2
        )


def test_built_in_metrics_leave_out_leads_without_weight():
    """Ignores a zero target and a huge error on the last day."""
    zeros = _LEVEL[:18].assign(y=[5.0, 10.0, 0.0] * 6)
    weights = (1, 1, 0)
    board = (
        forecast.Predictor(3, metric="mape", horizon_weight=weights)
        .fit(zeros, {"last": forecast.seasonal(1)}, windows=2)
        .leaderboard()
    )
    assert board["mape"].tolist() == [100, 100]
    worst = forecast.Ranking(0, 0, 0, 0, worst_horizon=1)
    models = {"early": _drifting(0, 1, 0), "late": _drifting(0, 0, 1000)}
    predictor = forecast.Predictor(3, metric=worst, horizon_weight=weights)
    votes = predictor.fit(_LEVEL, models, windows=2).weights
    assert votes == {"early": 0, "late": 1}


def test_distribution_reports_keep_running_totals():
    """Gives the running total at one lead, not the error of that day."""

    def bands(model):
        def spread(history, future, *, freq):
            rows = model(history, future, freq=freq)
            return pd.concat(
                rows.assign(quantile=level, prediction=rows.prediction + shift)
                for level, shift in ((0.1, -1), (0.5, 0), (0.9, 1))
            )

        return spread

    models = {name: bands(model) for name, model in _DRIFTS.items()}
    result = forecast.Predictor(
        3, metric="wcd", horizon_weight=(0, 1, 1)
    ).fit_quantiles(
        _LEVEL[:-3], models, windows=2, rank_by="point", ensemble=False
    )
    expected = {"short": (4 + 4) / 2, "even": (0 + 1) / 2}
    for board in (
        result.leaderboard,
        result.validation_scores(),
        result.evaluate(_LEVEL[-3:]),
    ):
        assert dict(zip(board.model, board.wcd)) == expected
    for board in (
        result.validation_scores(by=("horizon",)),
        result.evaluate(_LEVEL[-3:], by=("unique_id", "horizon")),
    ):
        scores = board.set_index(["model", "horizon"]).wcd
        assert scores["short"].to_dict() == {2: 4, 3: 4}
        assert scores["even"].to_dict() == {2: 0, 3: 1}
