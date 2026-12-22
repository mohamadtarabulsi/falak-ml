# SPDX-License-Identifier: SUL-1.0
"""Checks how pretrained table models are called, without downloads."""

import pickle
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


def _module(monkeypatch, name: str, prefix: str) -> None:
    """Installs a small module with the names that Falak uses."""
    module = types.ModuleType(name)
    setattr(module, f"{prefix}Classifier", _Recorded)
    setattr(module, f"{prefix}Regressor", _Recorded)
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(_Recorded, "calls", [])


@pytest.fixture(name="tabsil")
def _tabsil(monkeypatch):
    """Replaces the TabSil library."""
    _module(monkeypatch, "tabsil", "TabSil")


@pytest.fixture(name="tabicl")
def _tabicl(monkeypatch):
    """Replaces the TabICL library on a processor without 16-bit math."""
    _module(monkeypatch, "tabicl", "TabICL")
    monkeypatch.setattr(table_models, "_quick_cpu", lambda device: False)


@pytest.mark.usefixtures("tabsil")
def test_tabsil_receives_the_category_positions():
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


@pytest.mark.usefixtures("tabsil")
def test_skipped_columns_never_reach_the_model():
    inputs, answers = _rows()
    model = tables.TabSil(False, skip=("size", "other")).fit(inputs, answers)
    assert model.inputs_.columns.tolist() == ["city"]
    seen = []
    model.model_.predict = lambda given: seen.append(given) or answers
    model.predict(inputs[["city", "size"]])
    assert seen[0].columns.tolist() == ["city"]


@pytest.mark.usefixtures("tabsil")
def test_fewer_examples_keep_the_class_shares():
    inputs, _ = _rows(100)
    answers = np.repeat([0, 1], [80, 20])
    model = tables.TabSil(True, rows=10).fit(inputs, answers)
    assert np.bincount(model.answers_).tolist() == [8, 2]
    chosen = inputs["size"].isin(model.inputs_["size"]).to_numpy()
    np.testing.assert_array_equal(answers[chosen], model.answers_)


@pytest.mark.usefixtures("tabsil")
def test_many_rows_are_predicted_in_batches(monkeypatch):
    monkeypatch.setattr(table_models, "_BATCH", 4)
    inputs, answers = _rows(10)
    model = tables.TabSil(False).fit(inputs, answers)
    assert model.predict(inputs).shape == (10,)
    classes = tables.TabSil(True).fit(inputs, answers)
    assert classes.predict_proba(inputs).shape == (10, 3)
    assert classes.predict(inputs).tolist() == [0] * 10


@pytest.mark.usefixtures("tabicl")
@pytest.mark.parametrize("count, kept", [(10, True), (11, False)])
def test_tabicl_remembers_examples_of_up_to_ten_classes(count, kept):
    inputs, _ = _rows(44)
    tables.TabICL(True, members=3).fit(inputs, np.arange(44) % count)
    tables.TabICL(False).fit(inputs, np.arange(44.0))
    used = [call["kv_cache"] for call in _Recorded.calls]
    assert used == [kept, True]
    assert _Recorded.calls[0]["n_estimators"] == 3
    assert _Recorded.calls[0]["inference_config"] is None


@pytest.mark.usefixtures("tabicl")
def test_tabicl_reads_columns_with_all_digits(monkeypatch):
    monkeypatch.setattr(table_models, "_quick_cpu", lambda device: True)
    tables.TabICL(True).fit(*_rows())
    used = _Recorded.calls[0]["inference_config"]
    assert {name: step["use_amp"] for name, step in used.items()} == {
        "COL_CONFIG": False,
        "ROW_CONFIG": True,
        "ICL_CONFIG": True,
    }


@pytest.mark.usefixtures("tabicl")
def test_saved_models_read_the_examples_again():
    inputs, answers = _rows()
    model = tables.TabICL(True, rows=12).fit(inputs, answers)
    expected = model.predict_proba(inputs)
    stored = pickle.dumps(model)
    assert b"_Recorded" not in stored
    opened = pickle.loads(stored)
    np.testing.assert_array_equal(opened.predict_proba(inputs), expected)
    np.testing.assert_array_equal(opened.answers_, model.answers_)
    assert len(_Recorded.calls) == 2


def test_missing_library_names_the_extra(monkeypatch):
    for name in ("tabsil", "tabicl", "sdm"):
        monkeypatch.setitem(sys.modules, name, None)
    for kind in (tables.TabSil, tables.TabICL, tables.KumoTabular):
        with pytest.raises(ImportError, match=r"falak-ml\[table-models\]"):
            kind(True).fit(*_rows())
    with pytest.raises(ValueError, match="Expected size"):
        tables.KumoTabular(True, "tiny").fit(*_rows())


_LIBRARIES = {"sdm": "kumo", "tabicl": "tabicl", "tabsil": "tabsil"}


def _pretend(monkeypatch, found: list[str], gpu: bool) -> dict:
    """Returns what best adds with only the given libraries installed."""
    real = table_models.importlib.util.find_spec
    monkeypatch.setattr(
        table_models.importlib.util,
        "find_spec",
        lambda name: (
            real("os" if name in found else "no_such_library")
            if name in _LIBRARIES
            else real(name)
        ),
    )
    monkeypatch.setattr(table_models, "_on_gpu", lambda: gpu)
    best = _lineup.models(True, "best", ["name spelling 11"])
    usual = _lineup.models(True, "balanced")
    return {name: best[name] for name in set(best) - set(usual)}


def test_best_preset_suits_the_computer(monkeypatch):
    found = _pretend(monkeypatch, [*_LIBRARIES], gpu=False)
    assert {name: model.rows for name, model in found.items()} == {
        "kumo": 10_000,
        "tabicl": 10_000,
    }
    found = _pretend(monkeypatch, [*_LIBRARIES], gpu=True)
    assert set(found) == set(_LIBRARIES.values())
    assert {model.device for model in found.values()} == {"cuda"}
    assert {model.skip for model in found.values()} == {("name spelling 11",)}


@pytest.mark.parametrize(
    "classes, first", [(0, "kumo"), (10, "kumo"), (11, "tabicl")]
)
def test_kumo_comes_later_with_many_classes(monkeypatch, classes, first):
    monkeypatch.setattr(table_models, "_found", lambda library: True)
    monkeypatch.setattr(table_models, "_on_gpu", lambda: False)
    lineup = list(_lineup.models(classes, "best"))
    assert lineup[2] == first
    assert {"kumo", "tabicl"} < set(lineup)


@pytest.mark.parametrize("gpu", [False, True])
def test_best_preset_uses_the_libraries_it_finds(monkeypatch, gpu):
    assert not _pretend(monkeypatch, [], gpu)
    assert set(_pretend(monkeypatch, ["tabicl"], gpu)) == {"tabicl"}


class _Kumo:
    """Stands in for the pretrained network and answers 0, 1, 2 in turn."""

    def fit(self, inputs, answers, num_estimators, generator):
        """Remembers the examples and what was asked for."""
        del generator
        self.seen = (len(inputs), list(answers.columns), num_estimators)

    def predict(self, inputs):
        """Returns chances of 1, 3 and 6 in ten, in an order of its own."""
        torch = pytest.importorskip("torch")
        return types.SimpleNamespace(
            numerical=torch.tensor([[3.0, 6.0, 1.0]] * len(inputs)),
            columns={"numerical": ["1", "2", "0"]},
        )


@pytest.fixture(name="kumo")
def _kumo(monkeypatch):
    """Replaces the library and the shared weights."""
    pytest.importorskip("torch")
    module = types.ModuleType("sdm")
    module.TableTensor = types.SimpleNamespace(
        from_pandas=lambda df, stypes, device: df
    )
    monkeypatch.setitem(sys.modules, "sdm", module)
    shared = _Kumo()
    monkeypatch.setattr(table_models, "_kumo", lambda *names: shared)
    return shared


def test_kumo_sorts_classes_as_the_other_models_do(kumo):
    inputs, answers = _rows()
    model = tables.KumoTabular(True, members=2).fit(inputs, answers)
    chances = model.predict_proba(inputs)
    np.testing.assert_allclose(chances, [[0.1, 0.3, 0.6]] * 30, rtol=1e-6)
    assert model.predict(inputs).tolist() == [2] * 30
    assert model.model_.seen == (30, ["answer"], 2)
    assert not hasattr(kumo, "seen")


def test_copies_of_kumo_remember_their_own_examples(kumo):
    del kumo
    inputs, answers = _rows()
    first = tables.KumoTabular(True).fit(inputs, answers)
    tables.KumoTabular(True).fit(inputs[:9], answers[:9])
    assert first.model_.seen[0] == 30
