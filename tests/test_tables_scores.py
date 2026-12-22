# SPDX-License-Identifier: SUL-1.0
"""Check row weights, own metrics and scores on new rows of tables."""

import numpy as np
import pandas as pd
import pytest
from sklearn import dummy
from sklearn import linear_model
from sklearn import metrics
from sklearn import neighbors
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.tables import TablePredictor


@pytest.fixture(name="table")
def _table() -> pd.DataFrame:
    """Returns answers that follow one of two inputs."""
    random = np.random.default_rng(0)
    table = pd.DataFrame(random.normal(size=(600, 2)), columns=["a", "b"])
    noise = random.normal(size=600)
    table["price"] = 3 * table["a"] + noise
    table["left"] = np.where(table["a"] + noise > 0, "yes", "no")
    return table


def _lines() -> dict:
    """Returns two quick models, one of which learns nothing."""
    return {
        "line": linear_model.LinearRegression(),
        "median": dummy.DummyRegressor(strategy="median"),
    }


def test_row_weights_change_what_models_learn(table):
    """Counts only the rows of one of two groups with different slopes."""
    data = table[["a", "b"]].assign(
        price=np.where(table["b"] > 0, 3, -3) * table["a"],
        trust=(table["b"] > 0) * 1.0,
    )
    predictor = TablePredictor("price", sample_weight="trust")
    predictor.fit(data, {"line": linear_model.LinearRegression()})
    new = pd.DataFrame({"a": [1.0, 2.0], "b": [0.0, 0.0]})
    assert predictor.predict(new).to_numpy() == pytest.approx([3, 6], abs=0.01)
    assert predictor.columns()["name"].tolist() == ["a", "b"]


def test_row_weights_reach_the_last_step_of_a_pipeline(table):
    """Fits a pipeline by hand with the same weights."""
    model = pipeline.make_pipeline(
        preprocessing.StandardScaler(), linear_model.Ridge(alpha=100)
    )
    data = table[["a", "b", "price"]].assign(trust=np.arange(600) % 5)
    predictor = TablePredictor("price", sample_weight="trust")
    predictor.fit(data, {"line": model}, folds=2)
    plain = TablePredictor("price").fit(
        data.drop(columns="trust"), {"line": model}, folds=2
    )
    new = data[["a", "b"]].head()
    assert not np.allclose(predictor.predict(new), plain.predict(new))


def test_bad_row_weights_say_what_is_wrong(table):
    """Tries missing, negative and zero weights and a model without them."""
    data = table[["a", "price"]]
    predictor = TablePredictor("price", sample_weight="trust")
    with pytest.raises(ValueError, match="Missing columns.*trust"):
        predictor.fit(data, _lines())
    with pytest.raises(ValueError, match="trust needs a number from 0 up"):
        predictor.fit(data.assign(trust=-1), _lines())
    with pytest.raises(ValueError, match="needs a number"):
        predictor.fit(data.assign(trust=np.nan), _lines())
    with pytest.raises(ValueError, match="trust is 0 in every row"):
        predictor.fit(data.assign(trust=0), _lines())
    with pytest.raises(ValueError, match="KNeighborsRegressor takes no row"):
        predictor.fit(
            data.assign(trust=1), {"near": neighbors.KNeighborsRegressor()}
        )


def test_your_own_metric_ranks_the_models(table):
    """Prefers the constant when errors in one direction cost much."""

    def dear(actual, predicted):
        """Costs a lot when the prediction is above zero."""
        assert len(actual) == len(predicted)
        return float((np.asarray(predicted) > 0.5).mean())

    data = table[["a", "b", "price"]]
    predictor = TablePredictor("price", metric=dear).fit(data, _lines())
    board = predictor.leaderboard()
    assert board["model"][0] in {"median", "ensemble", "average"}
    assert board.columns[1] == "dear"
    assert "rmse" in board


def test_your_own_metric_for_classes_gets_the_chances(table):
    """Computes the log loss itself and compares it with the usual one."""

    def own(actual, chances):
        """Returns the log loss from a column of chances per class."""
        assert chances.columns.tolist() == ["no", "yes"]
        return metrics.log_loss(actual, chances, labels=["no", "yes"])

    data = table[["a", "b", "left"]]
    lines = {"line": linear_model.LogisticRegression()}
    board = TablePredictor("left", metric=own).fit(data, lines).leaderboard()
    assert board["own"].to_numpy() == pytest.approx(board["log_loss"])


def test_new_rows_are_scored_like_scikit_learn_does(table):
    """Compares evaluate and leaderboard with the metrics themselves."""
    past, new = (
        table[["a", "b", "price"]][:400],
        table[["a", "b", "price"]][400:],
    )
    predictor = TablePredictor("price").fit(past, _lines(), keep="all")
    scores = predictor.evaluate(new)
    found = predictor.predict(new)
    assert list(scores) == ["rmse", "mae"]
    assert scores["mae"] == pytest.approx(
        metrics.mean_absolute_error(new["price"], found)
    )
    board = predictor.leaderboard(new).set_index("model")
    assert {"line", "median", "average"} <= set(board.index)
    for name in ("line", "median"):
        alone = predictor.predict(new, model=name)
        assert board["mae"][name] == pytest.approx(
            metrics.mean_absolute_error(new["price"], alone)
        )
    assert board["weight"].sum() == pytest.approx(1)


def test_one_model_gives_its_own_chances(table):
    """Asks for a model by name, for the mix and for a wrong name."""
    data = table[["a", "b", "left"]]
    lines = {
        "line": linear_model.LogisticRegression(),
        "guess": dummy.DummyClassifier(strategy="prior"),
    }
    predictor = TablePredictor("left").fit(data, lines, keep="all")
    alone = predictor.predict_chances(data, model="guess")
    assert alone["yes"].nunique() == 1
    pd.testing.assert_frame_equal(
        predictor.predict_chances(data, model="ensemble"),
        predictor.predict_chances(data),
    )
    with pytest.raises(ValueError, match="isn't in.*Choose one of these"):
        predictor.predict(data, model="lines")


def test_models_outside_the_mix_need_keep_all(table):
    """Asks for a model that the default doesn't keep."""
    data = table[["a", "b", "price"]]
    predictor = TablePredictor("price").fit(data, _lines())
    with pytest.raises(ValueError, match="Fit with keep='all'"):
        predictor.predict(data, model="median")
    with pytest.raises(ValueError, match="keep must be 'blend' or 'all'"):
        TablePredictor("price").fit(data, _lines(), keep="some")


def test_rows_without_an_answer_are_left_out_of_the_score(table):
    """Blanks one answer and expects the score of the other rows."""
    data = table[["a", "b", "price"]]
    predictor = TablePredictor("price").fit(data, _lines())
    blank = data.assign(price=data["price"].where(data.index > 0))
    with pytest.warns(UserWarning, match="Left out 1 rows") as caught:
        found = predictor.evaluate(blank)
    assert found == predictor.evaluate(data.iloc[1:])
    assert caught[0].filename == __file__
