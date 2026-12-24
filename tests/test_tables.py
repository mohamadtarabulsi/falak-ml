# SPDX-License-Identifier: SUL-1.0
"""Checks training, choosing and saving models for ordinary tables."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base
from sklearn import compose
from sklearn import dummy
from sklearn import linear_model
from sklearn import pipeline
from sklearn import tree

from falak_ml import checks
from falak_ml import tables
from falak_ml.forecast import _input_leaks
from falak_ml.tables import _answers


def _homes(count: int = 240, seed: int = 0) -> pd.DataFrame:
    """Makes prices from an area, a city and noise."""
    rng = np.random.default_rng(seed)
    area = rng.uniform(50, 250, count)
    city = rng.choice(["Austin", "Houston", "Dallas"], count)
    premium = pd.Series(city).map({"Austin": 90.0, "Houston": 0, "Dallas": 30})
    return pd.DataFrame(
        {
            "area": area,
            "city": city,
            "noise": rng.normal(size=count),
            "price": 2 * area + premium + rng.normal(0, 20, count),
        }
    )


def _churn(count: int = 300) -> pd.DataFrame:
    """Makes a yes or no answer that depends on two inputs."""
    rng = np.random.default_rng(1)
    calls, months = rng.poisson(2, count), rng.uniform(0, 48, count)
    chance = 1 / (1 + np.exp(-(calls - months / 12)))
    left = np.where(rng.uniform(size=count) < chance, "yes", "no")
    return pd.DataFrame({"calls": calls, "months": months, "left": left})


def _tree(depth: int) -> pipeline.Pipeline:
    """Builds one tree on the number columns, which ignores the city."""
    numbers = compose.make_column_selector(dtype_include="number")
    return pipeline.make_pipeline(
        compose.make_column_transformer(("passthrough", numbers)),
        tree.DecisionTreeRegressor(max_depth=depth, random_state=0),
    )


class _Numeric(base.BaseEstimator, base.RegressorMixin):
    """Fits a straight line to the number columns alone."""

    def fit(self, inputs, answers):
        """Fits the line."""
        self.names_ = list(inputs.select_dtypes("number"))
        self.model_ = linear_model.LinearRegression()
        self.model_.fit(inputs[self.names_], answers)
        return self

    def predict(self, inputs):
        """Evaluates the line."""
        return self.model_.predict(inputs[self.names_])


class _Broken(base.BaseEstimator, base.RegressorMixin):
    """Fails like a model that can't handle the table."""

    def fit(self, inputs, answers):
        """Refuses every table."""
        raise ValueError("no luck")


def test_presets_find_the_signal_in_numbers():
    train, test = _homes(), _homes(200, seed=9)
    model = tables.TablePredictor("price").fit(train, preset="fast", n_jobs=2)
    board = model.leaderboard()
    assert board["model"].iat[-1] == "average"
    assert set(board["model"]) == {
        "average",
        "linear",
        "boosted",
        "forest",
        "ensemble",
    }
    predicted = model.predict(test)
    error = np.sqrt(np.mean((predicted - test["price"]) ** 2))
    # The noise alone has a standard deviation of 20.
    assert error < 26
    assert board["rmse"].iat[0] == pytest.approx(error, rel=0.25)
    assert predicted.name == "price"


def test_an_answer_written_as_an_amount_is_a_number(tmp_path):
    """Dollar signs change neither the scores nor the check of a file."""
    plain = _homes().drop(columns="city")
    written = plain.assign(price=[f"${x:,.6f}" for x in plain["price"]])
    path = tmp_path / "homes.csv"
    written.to_csv(path, index=False)
    models = {"linear": linear_model.LinearRegression()}
    wanted, *others = [
        tables.TablePredictor("price").fit(data, models, n_jobs=1)
        for data in (plain, written, path)
    ]
    for model in others:
        errors = model.leaderboard()["rmse"].tolist()
        assert errors == pytest.approx(wanted.leaderboard()["rmse"].tolist())
        assert model.importance(path)["input"].iat[0] == "area"
        for data in (path, written):
            found = checks.check_model(model, data, target="price")
            assert found.task == "regression"


def test_chances_add_up_and_beat_the_class_shares():
    data = _churn()
    model = tables.TablePredictor("left").fit(data, preset="fast", n_jobs=2)
    chances = model.predict_chances(data.head(10))
    assert list(chances) == ["no", "yes"]
    np.testing.assert_allclose(chances.sum(axis=1), 1)
    named = model.predict(data.head(10))
    assert (named == chances.idxmax(axis=1)).all()
    scores = model.leaderboard().set_index("model")["log_loss"]
    assert scores.iloc[0] < scores["average"] - 0.05
    assert "Predicts which of 2 classes left is: no, yes." in model.report()


def test_boosting_libraries_join_the_balanced_preset():
    pytest.importorskip("lightgbm")
    pytest.importorskip("xgboost")
    pytest.importorskip("catboost")
    data = _churn(150).assign(city=["a", None, "b"] * 50)
    model = tables.TablePredictor("left").fit(data, folds=2, n_jobs=1)
    found = set(model.leaderboard()["model"])
    assert {"lightgbm", "xgboost", "catboost", "extra_trees"} <= found
    assert not model.report().count("Models left out")


def test_leaderboard_scores_match_the_held_out_predictions():
    data = _homes(60)
    model = tables.TablePredictor("price", metric="mae")
    model.fit(data, {"shallow": _Numeric()}, folds=3, n_jobs=1)
    held = model.held_out_predictions()
    assert held["row"].tolist() == list(range(60))
    np.testing.assert_allclose(held["actual"], data["price"])
    score = (held["actual"] - held["prediction"]).abs().mean()
    board = model.leaderboard().set_index("model")
    assert board.loc["shallow", "mae"] == pytest.approx(score)
    assert board.loc["shallow", "weight"] == 1
    # A model that never saw the row can't match one that did.
    fitted = (model.predict(data) - data["price"]).abs().mean()
    assert fitted < score


def test_ensemble_is_used_only_when_it_wins():
    data = _homes(200)
    model = tables.TablePredictor("price")
    model.fit(data, {"line": _Numeric(), "bad": _tree(1)}, n_jobs=1)
    board = model.leaderboard()
    best = board["model"].iat[0]
    weights = board.set_index("model")["weight"]
    assert weights.sum() == pytest.approx(1)
    assert (weights[best] == 1) == (best != "ensemble")


def test_failed_models_are_left_out_and_explained():
    model = tables.TablePredictor("price")
    model.fit(
        _homes(60)[["area", "price"]],
        {"broken": _Broken(), "works": _tree(3)},
        n_jobs=1,
    )
    assert "broken" not in set(model.leaderboard()["model"])
    assert "- broken: ValueError: no luck" in model.report()
    with pytest.raises(ValueError, match="No model could be trained"):
        model.fit(_homes(60), {"broken": _Broken()}, n_jobs=1)
    # The earlier result survives the failed attempt.
    assert len(model.predict(_homes(3))) == 3


def test_time_limit_skips_later_models():
    model = tables.TablePredictor("price")
    chosen = {"first": _Numeric(), "second": _Numeric()}
    model.fit(_homes(60), chosen, time_limit=0, n_jobs=1)
    assert "second" not in set(model.leaderboard()["model"])
    assert "- second: skipped after the time limit" in model.report()


def test_one_model_is_trained_even_if_the_time_is_over():
    """Reading long texts can take all of it, and a guess alone is no use."""
    model = tables.TablePredictor("price").fit(
        _homes(300), preset="fast", time_limit=0, n_jobs=1
    )
    board = model.leaderboard()
    assert set(board["model"]) == {"linear", "average"}
    error = board.set_index("model").iloc[:, 0]
    assert error["linear"] < 0.5 * error["average"]


def test_unrelated_inputs_are_reported_as_useless():
    rng = np.random.default_rng(3)
    data = pd.DataFrame(rng.normal(size=(120, 2)), columns=["x", "y"])
    model = tables.TablePredictor("y").fit(data, {"tree": _tree(6)}, n_jobs=1)
    assert model.leaderboard()["model"].iat[0] == "average"
    assert "Don't use it" in model.report()


def test_a_copy_of_the_answer_raises_a_warning():
    data = _homes(200)
    data["invoice"] = data["price"] * 1.08 + 3
    model = tables.TablePredictor("price")
    with pytest.warns(_input_leaks.LeakageWarning, match="'invoice' almost"):
        model.fit(data, {"tree": _tree(3)}, n_jobs=1)
    clean = tables.TablePredictor("price", roles={"invoice": "ignored"})
    clean.fit(data, {"tree": _tree(3)}, n_jobs=1)


def test_a_label_written_as_a_code_raises_a_warning():
    data = _churn(120)
    data["status"] = data["left"].map({"yes": "closed", "no": "open"})
    model = tables.TablePredictor("left")
    with pytest.warns(_input_leaks.LeakageWarning, match="'status' almost"):
        model.fit(data, {"guess": dummy.DummyClassifier()}, n_jobs=1)


def test_ranges_cover_the_requested_share():
    model = tables.TablePredictor("price")
    model.fit(_homes(400), {"line": _Numeric()}, n_jobs=1)
    new = _homes(1000, seed=5)
    found = model.predict_range(new, level=0.8)
    inside = new["price"].between(found["lower"], found["upper"])
    assert inside.mean() == pytest.approx(0.8, abs=0.06)
    with pytest.raises(ValueError, match="Too few rows"):
        model.predict_range(new, level=0.999)
    with pytest.raises(ValueError, match="between zero and one"):
        model.predict_range(new, level=1)


def test_importance_finds_the_inputs_that_matter():
    data = _homes(200)
    model = tables.TablePredictor("price")
    model.fit(data, {"tree": _Numeric()}, n_jobs=1)
    for rows in (data, _homes(100, seed=4)):
        table = model.importance(rows).set_index("input")
        assert table.index[0] == "area"
        assert table.loc["area", "importance"] > 50
        assert abs(table.loc["noise", "importance"]) < 3
        assert table.loc["city", "importance"] == 0
    with pytest.raises(ValueError, match="at least one shuffle"):
        model.importance(data, repeats=0)


def test_time_tests_later_rows_and_then_trains_on_all():
    data = _homes(120).assign(sold=np.arange(120))
    model = tables.TablePredictor("price", time="sold")
    model.fit(data, {"line": _Numeric()}, folds=3, n_jobs=1)
    assert model.held_out_predictions()["row"].tolist() == list(range(30, 120))
    line = _Numeric().fit(data[["area", "noise"]], data["price"])
    np.testing.assert_allclose(model.predict(data), line.predict(data))


def test_time_judges_the_inputs_on_the_latest_rows():
    """In the latest rows the noise works the other way round."""
    data = _homes(240).assign(sold=np.arange(240)[::-1])
    data["price"] += 40.0 * data["noise"] * np.where(data["sold"] < 180, 1, -1)
    model = tables.TablePredictor("price", time="sold")
    model.fit(data, {"line": _Numeric()}, folds=3, n_jobs=1)
    table = model.importance(data).set_index("input")["importance"]
    assert table["area"] > 50 and table["noise"] < -1
    new = _homes(100, seed=4).assign(sold=240)
    assert model.importance(new)["input"].iat[0] == "area"


def test_equal_latest_answers_are_judged_with_earlier_ones():
    data = _churn(240).assign(day=np.arange(240))
    data.loc[170:, "left"] = "no"
    model = tables.TablePredictor("left", time="day", metric="roc_auc")
    model.fit(data, preset="fast", folds=3, n_jobs=1)
    table = model.importance(data).set_index("input")["importance"]
    assert table["calls"] > 0.02 and table["months"] > 0.02


def test_files_of_older_versions_say_whether_they_beat_a_guess(tmp_path):
    """Up to 0.10.0 they hold the verdict, but not how large the gain is."""
    # pylint: disable=protected-access
    model = tables.TablePredictor("price")
    model.fit(_homes(60), {"tree": _tree(3)}, folds=2, n_jobs=1)
    assert model.beats_guess() and model.beats_guess(tried=3)
    del vars(model._fit)["gain"]
    model.save(tmp_path / "old.falak")
    old = tables.TablePredictor.load(tmp_path / "old.falak", trusted=True)
    assert old.beats_guess() and old.beats_guess(tried=10**9)


def test_saved_predictor_gives_the_same_answers(tmp_path):
    data, path = _homes(60), tmp_path / "prices.joblib"
    model = tables.TablePredictor("price")
    model.fit(data, {"tree": _tree(3)}, folds=2, n_jobs=1)
    model.save(path)
    loaded = tables.TablePredictor.load(path, trusted=True)
    pd.testing.assert_series_equal(loaded.predict(data), model.predict(data))
    pd.testing.assert_frame_equal(loaded.columns(), model.columns())


def test_files_are_read_and_row_labels_are_kept(tmp_path):
    path = tmp_path / "homes.csv"
    _homes(60).to_csv(path, index=False)
    model = tables.TablePredictor("price")
    model.fit(path, {"tree": _tree(3)}, folds=2, n_jobs=1)
    new = _homes(3).set_axis(["a", "b", "c"]).drop(columns="price")
    assert list(model.predict(new).index) == ["a", "b", "c"]
    assert len(model.predict(path)) == 60
    # Files hold text, but plain numbers need no mention.
    assert model.columns()["note"].eq("").all()


def test_groups_are_kept_together_and_not_used_as_input():
    data = _homes(60).assign(owner=np.repeat(np.arange(12), 5))
    model = tables.TablePredictor("price", group="owner")
    model.fit(data, {"tree": _tree(3)}, folds=3, n_jobs=1)
    held = model.held_out_predictions()
    assert held.groupby(data["owner"])["fold"].nunique().eq(1).all()
    assert "owner" not in set(model.columns()["name"])


def test_wrong_use_is_explained():
    model = tables.TablePredictor("price")
    with pytest.raises(ValueError, match="Call fit first"):
        model.predict(_homes(3))
    with pytest.raises(ValueError, match="Missing columns: .'price'"):
        model.fit(_homes(30).drop(columns="price"))
    with pytest.raises(ValueError, match="Expected preset"):
        model.fit(_homes(30), preset="huge")
    with pytest.raises(ValueError, match="are reserved"):
        model.fit(_homes(30), {"ensemble": _tree(2)})
    with pytest.raises(ValueError, match="Expected a mapping"):
        model.fit(_homes(30), {})
    model.fit(_homes(30), {"tree": _tree(2)}, folds=2, n_jobs=1)
    with pytest.raises(ValueError, match="Missing columns: .'area'"):
        model.predict(_homes(3).drop(columns="area"))
    with pytest.raises(ValueError, match="a column of classes"):
        model.predict_chances(_homes(3))


def test_rows_without_an_answer_are_left_out():
    """Blank answers change neither the models nor the row numbers."""
    homes = _homes()
    gaps = homes.copy()
    gaps.loc[::12, "price"] = np.nan
    known = gaps.dropna()
    models = {"line": _Numeric()}
    expected = tables.TablePredictor("price").fit(known, models)
    predictor = tables.TablePredictor("price")
    with pytest.warns(UserWarning, match="Left out 20 rows without an answer"):
        predictor.fit(gaps, models)
    np.testing.assert_allclose(
        predictor.predict(homes), expected.predict(homes)
    )
    tested = predictor.held_out_predictions()
    assert tested["row"].tolist() == known.index.tolist()
    np.testing.assert_allclose(tested["actual"], known["price"])
    with pytest.warns(UserWarning, match="without an answer"):
        found = predictor.importance(gaps)
    pd.testing.assert_frame_equal(found, expected.importance(known))


def test_codes_for_a_missing_answer_are_not_learned():
    """People type -999 or 999999 where nobody knew the price."""
    homes = _homes()
    models = {"line": _Numeric()}
    expected = tables.TablePredictor("price").fit(homes[4:], models)
    coded = homes.astype({"price": float})
    coded.loc[:1, "price"], coded.loc[2:3, "price"] = -999, 999999
    predictor = tables.TablePredictor("price")
    with pytest.warns(UserWarning, match="Left out 4 rows without an answer"):
        predictor.fit(coded, models)
    np.testing.assert_allclose(
        predictor.predict(homes), expected.predict(homes)
    )
    said = "Took -999 and 999999 in price for a missing answer (4 rows)."
    assert said in predictor.report()


@pytest.mark.parametrize(
    ("values", "found"),
    [
        ([1, 2, 2, 999, 999], 2),
        (["yes", "no", "-999", "-999"], 2),
        (["A10", "B2", "999", "999"], 0),
        (["12", "14", "-999", "-999"], 2),
        # One such number can be a slip or a real value.
        ([1, 2, 2, 3, 999], 0),
        # Prices that end in 99 are common.
        ([250, 799, 999, 999, 120], 0),
        # Balances can be far below zero.
        ([-4000, 2500, -999, -999, 80], 0),
        ([999, 999, 999], 0),
    ],
)
def test_only_far_and_repeated_codes_stand_for_no_answer(values, found):
    column = pd.Series(values, name="value")
    assert _answers.coded(column).sum() == found
    assert len(_answers.given(column)) == len(values) - found


@pytest.mark.parametrize("blank", [None, " "])
def test_a_table_without_answers_is_refused(blank):
    """There is nothing to learn if the whole column is blank."""
    homes = _homes(20).assign(price=blank)
    with pytest.raises(ValueError, match="No row has an answer in 'price'"):
        tables.TablePredictor("price").fit(homes)
