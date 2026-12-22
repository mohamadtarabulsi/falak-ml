# SPDX-License-Identifier: SUL-1.0
"""Checks how pretrained table models are called, without downloads."""

import sys
import types

import numpy as np
import pandas as pd
import pytest

from falak_ml import tables
from falak_ml.tables import _lineup
from falak_ml.tables import table_models


def _rows(count: int = 30) -> tuple[pd.DataFrame, np.ndarray]:
    """Provides one number, one category and an answer of three classes."""
    rng = np.random.default_rng(0)
    inputs = pd.DataFrame(
        {
            "size": rng.normal(size=count),
            "city": pd.Categorical(rng.choice(["a", "b"], count)),
        }
    )
    return inputs, np.arange(count) % 3


class _Recorded:
    """Stands in for a TabSil estimator and keeps what it was given."""

    calls: list[dict] = []

    def __init__(self, **options):
        self.calls.append(options)

    def fit(self, inputs, answers):
        """Keeps the class shares and the mean."""
        self.mean = float(np.mean(answers))
        self.shares = np.bincount(np.asarray(answers, int)) / len(inputs)
        return self

    def predict(self, inputs):
        """Returns the mean."""
        return np.full(len(inputs), self.mean, dtype=np.float32)

    def predict_proba(self, inputs):
        """Returns the class shares."""
        return np.tile(self.shares, (len(inputs), 1))


@pytest.fixture(name="tabsil")
def _tabsil(monkeypatch):
    """Installs a small module with the names that Falak uses."""
    module = types.ModuleType("tabsil")
    module.TabSilClassifier = _Recorded
    module.TabSilRegressor = _Recorded
    monkeypatch.setitem(sys.modules, "tabsil", module)
    monkeypatch.setattr(_Recorded, "calls", [])
    return module


def test_tabsil_receives_the_category_positions(tabsil):
    del tabsil
    inputs, answers = _rows()
    model = tables.TabSil(True, members=2).fit(inputs, answers)
    assert _Recorded.calls == [
        {
            "n_estimators": 2,
            "categorical_features_indices": [1],
            "device": "cpu",
        }
    ]
    np.testing.assert_allclose(model.predict_proba(inputs), 1 / 3)
    numbers = tables.TabSil(False).fit(inputs, answers / 2)
    np.testing.assert_allclose(numbers.predict(inputs), 0.5)


def test_fewer_examples_keep_the_class_shares(tabsil):
    del tabsil
    inputs, _ = _rows(100)
    answers = np.repeat([0, 1], [80, 20])
    model = tables.TabSil(True, rows=10).fit(inputs, answers)
    assert np.bincount(model.answers_).tolist() == [8, 2]
    chosen = inputs["size"].isin(model.inputs_["size"]).to_numpy()
    np.testing.assert_array_equal(answers[chosen], model.answers_)


def test_many_rows_are_predicted_in_batches(tabsil, monkeypatch):
    del tabsil
    monkeypatch.setattr(table_models, "_BATCH", 4)
    inputs, answers = _rows(10)
    model = tables.TabSil(False).fit(inputs, answers)
    assert model.predict(inputs).shape == (10,)
    classes = tables.TabSil(True).fit(inputs, answers)
    assert classes.predict_proba(inputs).shape == (10, 3)
    assert classes.predict(inputs).tolist() == [0] * 10


def test_missing_library_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "tabsil", None)
    monkeypatch.setitem(sys.modules, "sdm", None)
    inputs, answers = _rows()
    with pytest.raises(ImportError, match=r"falak-ml\[table-models\]"):
        tables.TabSil(True).fit(inputs, answers)
    model = tables.KumoTabular(True).fit(inputs, answers)
    with pytest.raises(ImportError, match=r"falak-ml\[table-models\]"):
        model.predict(inputs)
    with pytest.raises(ValueError, match="Expected size"):
        tables.KumoTabular(True, "tiny").fit(inputs, answers).predict(inputs)


@pytest.mark.parametrize(
    "gpu, found",
    [(False, {"kumo": 1000}), (True, {"kumo": 50_000, "tabsil": 50_000})],
)
def test_best_preset_suits_the_computer(monkeypatch, gpu, found):
    real = table_models.importlib.util.find_spec
    monkeypatch.setattr(
        table_models.importlib.util,
        "find_spec",
        lambda name: name if name in ("sdm", "tabsil") else real(name),
    )
    monkeypatch.setattr(table_models, "_on_gpu", lambda: gpu)
    extra = _lineup.models(True, "best")
    for name in _lineup.models(True, "balanced"):
        del extra[name]
    assert {name: model.rows for name, model in extra.items()} == found


def test_best_preset_works_without_pretrained_libraries(monkeypatch):
    real = table_models.importlib.util.find_spec
    monkeypatch.setattr(
        table_models.importlib.util,
        "find_spec",
        lambda name: None if name in ("sdm", "tabsil") else real(name),
    )
    best = _lineup.models(False, "best")
    assert set(best) == set(_lineup.models(False, "balanced"))


def test_kumo_sorts_classes_as_the_other_models_do():
    pytest.importorskip("sdm")
    inputs, answers = _rows()
    model = tables.KumoTabular(True).fit(inputs, answers)
    assert model.classes_.tolist() == [0, 1, 2]
