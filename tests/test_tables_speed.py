# SPDX-License-Identifier: SUL-1.0
"""Checks that quicker predictions of tables are the same predictions."""

# pylint: disable=protected-access

from concurrent import futures
import math
import threading

import numpy as np
import pandas as pd
import pytest
from sklearn import dummy
from sklearn import ensemble
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml import _native
from falak_ml import tables
from falak_ml.forecast import _text_style
from falak_ml.tables import _answers
from falak_ml.tables import _blend
from falak_ml.tables import _boosters
from falak_ml.tables import _budget
from falak_ml.tables import _columns
from falak_ml.tables import _encoding
from falak_ml.tables import _last_fits
from falak_ml.tables import _serving
from falak_ml.tables import table_models
from tests import training_data

_KINDS = _answers.Answers("regression", "rmse")


_NEEDS_TREES = pytest.mark.skipif(
    not _boosters.installed(), reason="needs LightGBM or CatBoost"
)


def _numbers(count: int) -> tuple[pd.DataFrame, np.ndarray]:
    inputs, answers = training_data.waves(count)
    return inputs[["x"]], answers


def _spy(monkeypatch) -> list[tuple[int, int]]:
    """Notes the rows and the thread of every prediction."""
    seen = []
    predict = _answers.Answers.predict

    def noted(self, model, inputs):
        seen.append((len(inputs), threading.get_ident()))
        return predict(self, model, inputs)

    monkeypatch.setattr(_answers.Answers, "predict", noted)
    monkeypatch.setattr(_serving.joblib, "effective_n_jobs", lambda jobs: 4)
    return seen


@pytest.mark.parametrize("library", _boosters.NAMES)
def test_threads_share_the_rows_of_trees(library, monkeypatch):
    if not _native.usable(library):
        pytest.skip(f"{library} isn't installed")
    inputs, answers = _numbers(1001)
    model = _boosters.Booster(library, False, trees=20).fit(inputs, answers)
    expected = model.predict(inputs)
    seen = _spy(monkeypatch)
    found = _serving._predict(model, _KINDS, inputs)
    counts = [1001] if library == "lightgbm" else [248, 251, 251, 251]
    assert sorted(count for count, _ in seen) == counts
    np.testing.assert_array_equal(found[:, 0], expected)


@pytest.mark.parametrize("library", _boosters.NAMES)
def test_threads_get_the_right_answers_from_a_large_model(library, monkeypatch):
    if not _native.usable(library):
        pytest.skip(f"{library} isn't installed")
    inputs, answers = _numbers(2000)
    # LightGBM adds up so many trees in three blocks.
    model = _boosters.Booster(library, False, trees=1200).fit(inputs, answers)
    expected = model.predict(inputs)
    monkeypatch.setattr(_serving.joblib, "effective_n_jobs", lambda jobs: 4)
    alone = _serving._predict(model, _KINDS, inputs)
    np.testing.assert_array_equal(alone[:, 0], expected)
    with futures.ThreadPoolExecutor(4) as pool:
        found = pool.map(
            lambda _: _serving._predict(model, _KINDS, inputs), range(8)
        )
        for values in found:
            np.testing.assert_array_equal(values[:, 0], expected)


@pytest.mark.parametrize("classes", [0, 2, 3])
def test_blocks_of_trees_add_up_to_all_of_them(monkeypatch, classes):
    if not _native.usable("lightgbm"):
        pytest.skip("lightgbm isn't installed")
    inputs, answers = training_data.waves(500)
    if classes:
        answers = np.digitize(answers, [0, 1][: classes - 1]) + 5
    model = _boosters.Booster("lightgbm", classes > 0, trees=50)
    model.fit(inputs, answers)
    model.trees_ = 47
    monkeypatch.setattr(_boosters, "_BLOCK", 10)
    kind = "predict_proba" if classes else "predict"
    expected = getattr(model.model_, kind)(
        model._ready(inputs), num_iteration=47
    )
    found = getattr(model, kind)(inputs)
    np.testing.assert_allclose(found, expected, rtol=1e-12)
    named = model.model_.predict(model._ready(inputs), num_iteration=47)
    np.testing.assert_allclose(model.predict(inputs), named, rtol=1e-12)


def test_lightgbm_reads_a_table_as_numbers_only_once(monkeypatch):
    if not _native.usable("lightgbm"):
        pytest.skip("lightgbm isn't installed")
    inputs, answers = training_data.waves(500)
    letters = np.array(["a", "b", None, "c"], dtype=object)
    inputs["letter"] = pd.Categorical(letters[np.arange(500) % 4])
    inputs.loc[3, "x"] = np.nan
    inputs["whole"] = np.arange(500)
    answers = answers + np.arange(500) % 4
    model = _boosters.Booster("lightgbm", False, trees=30).fit(inputs, answers)
    ready = model._ready(inputs)
    expected = model.model_.predict(ready)
    seen = []
    trees = type(model.model_.booster_)
    predict = trees.predict
    monkeypatch.setattr(
        trees,
        "predict",
        lambda self, rows, **more: seen.append(type(rows))
        or predict(self, rows, **more),
    )
    np.testing.assert_array_equal(model.predict(inputs), expected)
    # Other names have to be looked up by LightGBM itself.
    fewer = inputs.assign(
        letter=inputs["letter"].cat.remove_unused_categories()
    )
    fewer["letter"] = fewer["letter"].cat.reorder_categories(["c", "b", "a"])
    np.testing.assert_array_equal(model.predict(fewer), expected)
    assert seen == [np.ndarray, pd.DataFrame]


@pytest.mark.parametrize("classes", [0, 3])
def test_forests_add_up_the_same_trees(monkeypatch, classes):
    inputs, answers = _numbers(1000)
    kinds, kind = _KINDS, ensemble.ExtraTreesRegressor
    if classes:
        answers = np.digitize(answers, [0, 1])
        kinds = _answers.Answers("multiclass", "log_loss", ("a", "b", "c"))
        kind = ensemble.RandomForestClassifier
    model = pipeline.make_pipeline(
        preprocessing.StandardScaler(), kind(20, random_state=0)
    ).fit(inputs, answers)
    expected = kinds.predict(model, inputs)
    seen = _spy(monkeypatch)
    found = _serving._predict(model, kinds, inputs)
    assert [count for count, _ in seen] == [250] * 4
    np.testing.assert_array_equal(found, expected)
    alone = _serving._predict(model[-1], kinds, inputs[:9].to_numpy())
    np.testing.assert_array_equal(
        alone, kinds.predict(model[-1], inputs[:9].to_numpy())
    )


@pytest.mark.parametrize("gap", [False, True])
def test_forests_that_need_more_than_numbers_predict_themselves(gap):
    """Words as a sparse table, and gaps, which some trees refuse."""
    inputs, answers = _numbers(300)
    if gap:
        inputs = inputs.mask(inputs > 1)
        step = preprocessing.FunctionTransformer()
    else:
        step = preprocessing.OneHotEncoder(handle_unknown="ignore")
        inputs = inputs.round()
    model = pipeline.make_pipeline(
        step, ensemble.RandomForestRegressor(5, random_state=0)
    ).fit(inputs, answers)
    found = _serving._predict(model, _KINDS, inputs)
    np.testing.assert_array_equal(found, _KINDS.predict(model, inputs))


@_NEEDS_TREES
def test_few_rows_and_other_models_stay_in_one_piece(monkeypatch):
    inputs, answers = _numbers(1000)
    trees = _boosters.Booster(_boosters.installed()[0], False, trees=5)
    trees.fit(inputs, answers)
    line = linear_model.LinearRegression().fit(inputs, answers)
    seen = _spy(monkeypatch)
    _serving._predict(trees, _KINDS, inputs[:99])
    _serving._predict(line, _KINDS, inputs)
    assert seen == [(99, threading.get_ident()), (1000, threading.get_ident())]


def test_models_learn_from_every_row_a_last_time():
    inputs, answers = training_data.waves(300)
    lineup = {
        "line": linear_model.LinearRegression(),
        "guess": dummy.DummyRegressor(),
    }
    lineup["line"] = pipeline.make_pipeline(
        preprocessing.OneHotEncoder(handle_unknown="ignore"), lineup["line"]
    )
    frame = inputs.assign(y=answers)
    model = tables.TablePredictor("y").fit(frame, lineup, keep="all")
    (part,) = model._state.parts
    assert set(part.models) == {"line", "guess"}
    assert part.models["guess"].predict(inputs[:1]) == pytest.approx(
        answers.mean()
    )
    guessed = model.predict(inputs, model="guess")
    assert guessed.to_numpy() == pytest.approx(answers.mean())


def _boosted(trees: int) -> _boosters.Booster:
    return _boosters.Booster(_boosters.installed()[0], False, trees=trees)


@_NEEDS_TREES
def test_only_models_with_many_trees_and_time_learn_from_every_row():
    table, folds = training_data.table(300)
    parts = [_serving.Part(fold.encoder, {}) for fold in folds]
    for part, fold in zip(parts, folds):
        for name, count in {"few": 99, "many": 100, "slow": 100}.items():
            model = _boosted(count).fit(fold.inputs, fold.targets)
            part.models[name] = model
    seconds = {"few": 1, "many": 5, "slow": 500}
    chosen = [
        _last_fits.spare(parts, seconds, 4, 1, _budget.Budget(limit))
        for limit in (None, 100, 5)
    ]
    # One more fit takes a fifth of the time for five folds and a quarter.
    assert chosen == [{"many", "slow"}, {"many"}, set()]
    served = table.serve(parts, 1, chosen[1])
    held = [sorted(part.models) for part in served]
    assert held == [["few", "slow"]] * 5 + [["many"]]


def test_rows_in_time_order_need_no_spare_time(monkeypatch):
    monkeypatch.setattr(_last_fits, "spare", None)
    inputs, answers = training_data.waves(200)
    frame = inputs.assign(y=answers, day=pd.date_range("2024", periods=200))
    model = tables.TablePredictor("y", time="day")
    model.fit(frame, {"guess": dummy.DummyRegressor()})
    (part,) = model._state.parts
    assert part.models["guess"].constant_.item() == pytest.approx(
        answers.mean()
    )


def test_folds_stay_beside_a_pretrained_model():
    class Reader(table_models.TabICL):
        """Guesses the mean without any weights."""

        def _read(self):
            return dummy.DummyRegressor().fit(self.inputs_, self.answers_)

    inputs, answers = _numbers(200)
    lineup = {"reader": Reader(False), "line": linear_model.Ridge()}
    frame = inputs.assign(y=answers)
    model = tables.TablePredictor("y").fit(frame, lineup, keep="all")
    held = [sorted(part.models) for part in model._state.parts]
    assert held == [["line"]] * 5 + [["reader"]]


def test_the_shortest_fits_that_end_in_time_are_chosen(monkeypatch):
    clock = training_data.Clock()
    monkeypatch.setattr(_budget, "time", clock)
    needed = {"a": 8, "b": 4, "c": 10, "d": 9}
    names = [
        "".join(sorted(_budget.Budget(limit).fitting(needed, 2)))
        for limit in (None, 16, 15, 10, 9, 7, 3)
    ]
    assert names == ["abcd", "abcd", "abd", "ab", "ab", "b", ""]


def test_each_model_saves_the_time_for_its_last_fit(monkeypatch):
    clock = training_data.Clock()
    monkeypatch.setattr(_budget, "time", clock)
    monkeypatch.setattr(_last_fits.joblib, "effective_n_jobs", lambda jobs: 2)
    budget = _budget.Budget(90)
    savings = _last_fits.Savings(5, 2, budget)
    assert savings.limit(math.inf) == math.inf
    # Two of five folds run at once, and every row takes a quarter longer.
    # So the last fit takes half as long as all folds.
    assert savings.limit(30) == pytest.approx(20)
    savings.add(20)
    assert budget.left() == pytest.approx(80)
    # A second one runs beside the first and needs no time of its own.
    assert savings.limit(16) == pytest.approx(16)
    savings.add(16)
    assert budget.left() == pytest.approx(80)
    # Both processors are busy for 9 of 10 seconds, so a third one adds up.
    assert savings.limit(24) == pytest.approx(20)
    savings.add(20)
    assert budget.left() == pytest.approx(76)
    savings.spend()
    assert budget.left() == pytest.approx(90)


def test_slow_models_that_hardly_help_leave_the_mix():
    rng = np.random.default_rng(0)
    actual = rng.normal(size=2000)
    noise = rng.normal(size=(3, 2000))
    found = {
        "forest": actual + noise[0],
        "catboost": actual + noise[1],
        "lightgbm": actual + noise[1] + 0.02 * noise[2],
    }
    found = {name: values[:, None] for name, values in found.items()}
    mixed = {"forest": 0.5, "catboost": 0.3, "lightgbm": 0.2}
    lighter = _blend.lighten(_KINDS, actual, found, mixed)
    # The forest makes other errors. LightGBM repeats those of CatBoost.
    assert set(lighter) == {"forest", "catboost"}
    alone = {"forest": 1.0}
    assert _blend.lighten(_KINDS, actual, found, alone) == alone


@pytest.mark.parametrize(
    "cells",
    [
        ["a", "b", None, "a", " b ", "n/a", "A"],
        [1, True, 1.0, "1", None, False, 0],
        [3.0, 4.0, np.nan, 3.0, 4.0, 3.0, 3.0],
        [3.5, 4.0, np.nan, 3.5, 4.0, 3.0, 3.0],
        [True, False, True, True, False, True, True],
    ],
)
def test_names_that_repeat_are_read_like_single_ones(cells):
    values = pd.Series(cells, index=range(10, 17), name="x")
    column = _columns.Column("x", "category")
    encoder = _encoding.Encoder((column,)).fit(values.to_frame())
    found = encoder.transform(values.to_frame())["x"]
    filled = _columns.plain_text(values)
    expected = encoder._category("x", filled)
    assert found.tolist() == list(expected)
    assert found.cat.categories.tolist() == expected.categories.tolist()


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize(
    "style",
    ["%m/%d/%Y %H:%M:%S", "%d.%m.%Y", "%d/%m/%y", "%b %d, %Y", "%Y-%m-%d"],
)
def test_dates_in_one_style_are_read_as_before(style, first):
    days = pd.Series(pd.date_range("2024-01-05", periods=40, freq="5D"))
    text = days.dt.strftime(style).astype(object)
    text[3] = None
    for last in (text[39], "2 March 2025", "soon"):
        text[39] = last
        expected = pd.to_datetime(
            text, format="mixed", dayfirst=first, errors="coerce"
        )
        found = _text_style._parsed(text, first, errors="coerce")
        pd.testing.assert_series_equal(found, expected)
