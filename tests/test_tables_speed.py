# SPDX-License-Identifier: SUL-1.0
"""Checks that quicker predictions of tables are the same predictions."""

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
from falak_ml.tables import _boosters
from falak_ml.tables import _budget
from falak_ml.tables import _last_fits
from falak_ml.tables import _serving
from falak_ml.tables import table_models
from tests import training_data

_KINDS = _answers.Answers("regression", "rmse")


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
    seen = _spy(monkeypatch)
    found = _serving._predict(model, _KINDS, inputs)
    assert sorted(count for count, _ in seen) == [248, 251, 251, 251]
    np.testing.assert_array_equal(found[:, 0], model.predict(inputs))


@pytest.mark.parametrize("jobs, blocks", [(None, 4), (1, 4), (2, 1)])
def test_forests_with_their_own_threads_are_left_alone(
    monkeypatch, jobs, blocks
):
    inputs, answers = _numbers(1000)
    model = pipeline.make_pipeline(
        preprocessing.StandardScaler(),
        ensemble.ExtraTreesRegressor(20, n_jobs=jobs, random_state=0),
    ).fit(inputs, answers)
    seen = _spy(monkeypatch)
    found = _serving._predict(model, _KINDS, inputs)
    assert len(seen) == blocks
    np.testing.assert_allclose(found[:, 0], model.predict(inputs), rtol=1e-14)


def test_few_rows_and_other_models_stay_in_one_piece(monkeypatch):
    inputs, answers = _numbers(1000)
    trees = _boosters.Booster(_boosters.installed()[0], False, trees=5)
    trees.fit(inputs, answers)
    line = linear_model.LinearRegression().fit(inputs, answers)
    seen = _spy(monkeypatch)
    _serving._predict(trees, _KINDS, inputs[:399])
    _serving._predict(line, _KINDS, inputs)
    assert seen == [(399, threading.get_ident()), (1000, threading.get_ident())]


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
