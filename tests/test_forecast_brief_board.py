# SPDX-License-Identifier: SUL-1.0
"""The short leaderboard names ties by date and the bias of the total."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _brief_board
from falak_ml.forecast import _objective as objectives

_DAYS = pd.date_range("2025-01-01", periods=60)
_SHOCK = np.random.default_rng(3).permutation([6.0, -4.0] * 30)


def _data(series=5, days=60):
    rng = np.random.default_rng(3)
    return pd.concat(
        pd.DataFrame(
            {
                "unique_id": f"store{number:02d}",
                "ds": _DAYS[:days],
                "y": rng.uniform(90, 110, days),
            }
        )
        for number in range(series)
    )


def _planted(data, change):
    """Forecasts the true outcome plus an error that depends on the date."""
    truth = data.set_index(["unique_id", "ds"])["y"]

    def model(history, future, *, freq):
        del history, freq
        rows = future[["unique_id", "ds"]].copy()
        actual = truth.loc[pd.MultiIndex.from_frame(rows)].to_numpy()
        day = _DAYS.get_indexer(rows["ds"])
        return rows.assign(prediction=change(actual, day))

    return model


def _boards(changes, *, windows=20, metric="mae", series=5):
    data = _data(series)
    models = {name: _planted(data, change) for name, change in changes.items()}
    predictor = forecast.Predictor(1, freq="D", metric=metric)
    # The final fit forecasts a date without an outcome.
    predictor.fit(data, models, windows=windows, weights={"steady": 1})
    return predictor.leaderboard(brief=True), predictor.leaderboard()


_CHANGES = {
    "steady": lambda y, day: y + 10,
    # All stores share the shock of a date. Its mean over all dates is one.
    "shaken": lambda y, day: y + 10 + _SHOCK[day],
    "far": lambda y, day: y - 13,
}


def test_ties_count_dates_and_not_rows():
    brief, full = _boards(_CHANGES)
    status = brief.set_index("model")["status"].to_dict()
    leader = brief["model"].iat[0]
    assert leader in ("steady", "ensemble")
    twin = ({"steady", "ensemble"} - {leader}).pop()
    assert status == {
        leader: "best",
        twin: "tied",
        "shaken": "tied",
        "far": "worse",
    }
    assert brief["model"].tolist() == full["model"].tolist()
    assert brief.columns.tolist() == ["model", "mae", "total_bias", "status"]
    pd.testing.assert_series_equal(brief["mae"], full["mae"])
    # Rows as the unit would have called the shaken model worse.
    shocks = np.repeat(_SHOCK[-20:], 5)
    assert shocks.mean() / (shocks.std() / np.sqrt(len(shocks))) > 1.96


def test_total_bias_is_a_share_of_the_total():
    changes = {
        "steady": lambda y, day: y * 1.1,
        "low": lambda y, day: y * np.where(day % 2, 0.7, 0.9),
        "cancels": lambda y, day: y + _SHOCK[day] - _SHOCK[-10:].mean(),
    }
    brief, _ = _boards(changes, windows=10, series=1)
    bias = brief.set_index("model")["total_bias"]
    actual = _data(1)["y"].to_numpy()[-10:]
    odd = actual[1::2].sum() if len(_DAYS) % 2 == 0 else actual[::2].sum()
    assert bias["steady"] == pytest.approx(0.1)
    share = odd / actual.sum()
    assert bias["low"] == pytest.approx(-0.3 * share - 0.1 * (1 - share))
    assert bias["cancels"] == pytest.approx(0, abs=1e-12)


def test_says_when_there_are_too_few_dates():
    brief, _ = _boards(_CHANGES, windows=7)
    status = brief.set_index("model")["status"]
    assert status["far"] == status["shaken"] == "too_few"


@pytest.mark.parametrize("metric", ["rmse", "wape", "smape", "balanced"])
def test_follows_the_loss_that_ranks_the_models(metric):
    changes = {
        "steady": lambda y, day: y + 1,
        "outlier": lambda y, day: y + np.where(day == 55, 9.0, 0.7),
        "far": lambda y, day: y - 30,
    }
    brief, full = _boards(changes, metric=metric)
    loss = "loss" if metric == "balanced" else metric
    assert brief.columns.tolist() == ["model", loss, "total_bias", "status"]
    assert brief[loss].is_monotonic_increasing
    pd.testing.assert_series_equal(brief[loss], full[loss])
    status = brief.set_index("model")["status"]
    assert status["outlier"] in ("tied", "best")
    assert status["far"] == "worse"


def test_large_misses_decide_only_when_the_metric_counts_them():
    changes = {
        "steady": lambda y, day: y + 3,
        # A miss of nine on about every fifth row, and of one on the others.
        "spiky": lambda y, day: y + np.where(y > 106, 9.0, 1.0),
    }
    for metric, worse in (("mae", "steady"), ("rmse", "spiky")):
        brief, _ = _boards(changes, metric=metric, series=20)
        status = brief.set_index("model")["status"]
        better = ({"steady", "spiky"} - {worse}).pop()
        assert status[worse] == "worse"
        assert status[better] in ("best", "tied")


def test_equal_models_are_rarely_called_worse():
    data = _data(1)
    predictor = forecast.Predictor(1, freq="D", metric="mae").fit(
        data, {"steady": _planted(data, _CHANGES["steady"])}, windows=20
    )
    rows = predictor.validation_predictions()
    rows = rows[rows["model"] == "steady"]
    objective = objectives.PredictorObjective(metric="mae")
    called = []
    for seed in range(30):
        noise = np.random.default_rng(seed).normal(0, 5, (3, len(rows)))
        table = pd.concat(
            rows.assign(model=str(number), prediction=rows["actual"] + errors)
            for number, errors in enumerate(noise)
        )
        board = objective.leaderboard(table)
        brief = _brief_board.shorten(board, table, objective)
        called.append((brief["status"] == "worse").any())
    assert np.mean(called) <= 0.1


def test_nothing_to_rank_without_validation():
    predictor = forecast.Predictor(1, freq="D").fit_single(
        _data(2), forecast.regression()
    )
    assert predictor.leaderboard(brief=True).empty


def test_staggered_groups_keep_their_own_ties():
    data = _data(2)
    late = data[data["unique_id"] == "store00"].iloc[:-3]
    data = pd.concat([late, data[data["unique_id"] == "store01"]])
    predictor = forecast.StaggeredPredictor(
        forecast.Predictor(1, metric="mae")
    ).fit(
        data,
        {
            name: _planted(_data(2), _CHANGES[name])
            for name in ("steady", "far")
        },
        windows=10,
    )
    brief = predictor.leaderboard(brief=True)
    assert brief.groupby("issue_at")["status"].first().tolist() == ["best"] * 2
    assert (brief.loc[brief["model"] == "far", "status"] == "worse").all()
