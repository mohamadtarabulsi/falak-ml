# SPDX-License-Identifier: SUL-1.0
"""Runs pretrained table models, which read the training rows as examples."""

import functools
import importlib
import importlib.util
from typing import Any

import numpy as np
import pandas as pd
from sklearn import base
from sklearn import model_selection

_SIZES = ("small", "medium", "large")
# Rows to predict at once, which bounds memory.
_BATCH = 2000


def _import(module: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError("Install falak-ml[table-models].") from error


@functools.lru_cache(maxsize=2)
def _kumo(task: str, size: str, device: str) -> Any:
    """Loads the weights that the library pins to a release."""
    sdm = _import("sdm")
    return sdm.models.KumoTabular(task=task, size=size, device=device)


def _sample(answers: np.ndarray, classes: bool, most: int | None):
    """Picks at most the given number of examples, in equal class shares."""
    rows = np.arange(len(answers))
    if most is None or len(rows) <= most:
        return rows
    chosen, _ = model_selection.train_test_split(
        rows,
        train_size=most,
        random_state=0,
        stratify=answers if classes else None,
    )
    return np.sort(chosen)


class InContext(base.BaseEstimator):
    """Keeps training rows as examples instead of adjusting any weights."""

    classes: bool
    rows: int | None

    def fit(self, inputs: pd.DataFrame, answers: np.ndarray) -> "InContext":
        """Stores the examples that every prediction reads."""
        answers = np.asarray(answers)
        chosen = _sample(answers, self.classes, self.rows)
        self.inputs_ = inputs.iloc[chosen].reset_index(drop=True)
        self.answers_ = answers[chosen]
        if self.classes:
            self.classes_ = np.unique(self.answers_)
        return self

    def predict(self, inputs: pd.DataFrame) -> np.ndarray:
        """Returns the expected number or the likeliest class."""
        result = self._batches(inputs)
        if self.classes:
            return self.classes_[result.argmax(axis=1)]
        return result

    def predict_proba(self, inputs: pd.DataFrame) -> np.ndarray:
        """Returns a chance per class."""
        return self._batches(inputs)

    def _batches(self, inputs: pd.DataFrame) -> np.ndarray:
        """Predicts a limited number of rows at a time."""
        starts = range(0, max(len(inputs), 1), _BATCH)
        return np.concatenate(
            [self._forward(inputs.iloc[at : at + _BATCH]) for at in starts]
        )

    def _forward(self, inputs: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class KumoTabular(InContext):
    """NVIDIA Kumo Tabular, released under the OpenMDW 1.1 license."""

    def __init__(
        self,
        classes: bool,
        size: str = "small",
        members: int = 8,
        rows: int | None = None,
        device: str = "cpu",
    ):
        """Chooses the weights and how many views of the table to average.

        Args:
            classes: Whether to predict classes instead of numbers.
            size: small, medium or large. Larger ones are more accurate and
                need a GPU on all but tiny tables.
            members: Shuffled views of the columns to average.
            rows: Most examples to read, picked at random. All by default.
            device: Where to run, such as cpu or cuda.
        """
        self.classes = classes
        self.size = size
        self.members = members
        self.rows = rows
        self.device = device

    def _table(self, sdm: Any, frame: pd.DataFrame) -> Any:
        """Marks each column as a number or a category."""
        kinds = {
            name: (
                "categorical"
                if isinstance(kind, pd.CategoricalDtype)
                else "numerical"
            )
            for name, kind in frame.dtypes.items()
        }
        return sdm.TableTensor.from_pandas(
            df=frame, stypes=kinds, device=self.device
        )

    def _forward(self, inputs: pd.DataFrame) -> np.ndarray:
        """Predicts new rows from the stored examples."""
        if self.size not in _SIZES:
            raise ValueError(f"Expected size in {_SIZES}")
        sdm = _import("sdm")
        torch = importlib.import_module("torch")
        task = "classification" if self.classes else "regression"
        model = _kumo(task, self.size, self.device)
        known = len(self.inputs_)
        rows = pd.concat([self.inputs_, inputs], ignore_index=True)
        table = self._table(sdm, rows)
        answers = pd.DataFrame({"answer": self.answers_})
        if self.classes:
            answers = answers.astype(str).astype("category")
        with torch.inference_mode():
            result = model(
                x_context=table[:known],
                y_context=self._table(sdm, answers),
                x_query=table[known:],
                num_estimators=self.members,
                # The same rows must get the same answer every time.
                generator=torch.Generator(self.device).manual_seed(0),
            )
        values = result.numerical.cpu().numpy().reshape(len(inputs), -1)
        if not self.classes:
            return values.mean(axis=1).astype(float)
        names = result.columns["numerical"]
        order = [names.index(str(label)) for label in self.classes_]
        values = values[:, order].astype(float)
        return values / values.sum(axis=1, keepdims=True)


class TabSil(InContext):
    """TabSil 1.5, released under the Apache 2.0 license."""

    def __init__(
        self,
        classes: bool,
        members: int = 8,
        rows: int | None = None,
        device: str = "cpu",
    ):
        """Chooses how many views of the table to average.

        Args:
            classes: Whether to predict classes instead of numbers.
            members: Differently prepared views of the table to average.
            rows: Most examples to read, picked at random. All by default.
            device: Where to run, such as cpu or cuda.
        """
        self.classes = classes
        self.members = members
        self.rows = rows
        self.device = device

    def fit(self, inputs: pd.DataFrame, answers: np.ndarray) -> "TabSil":
        """Reads the examples once, so that predictions are quick."""
        super().fit(inputs, answers)
        tabsil = _import("tabsil")
        kind = (
            tabsil.TabSilClassifier if self.classes else tabsil.TabSilRegressor
        )
        named = inputs.select_dtypes("category").columns
        self.model_ = kind(
            n_estimators=self.members,
            categorical_features_indices=[*inputs.columns.get_indexer(named)],
            device=self.device,
        ).fit(self.inputs_, self.answers_)
        return self

    def _forward(self, inputs: pd.DataFrame) -> np.ndarray:
        if self.classes:
            return np.asarray(self.model_.predict_proba(inputs), dtype=float)
        return np.asarray(self.model_.predict(inputs), dtype=float)


def _on_gpu() -> bool:
    return importlib.import_module("torch").cuda.is_available()


def installed(classes: bool) -> dict[str, base.BaseEstimator]:
    """Returns the pretrained models that suit this computer.

    Without a GPU only the smallest one runs, on at most 1,000 examples.
    """
    kumo = importlib.util.find_spec("sdm") is not None
    tabsil = importlib.util.find_spec("tabsil") is not None
    models: dict[str, base.BaseEstimator] = {}
    if not kumo and not tabsil:
        return models
    if not _on_gpu():
        if kumo:
            models["kumo"] = KumoTabular(classes, members=4, rows=1000)
        return models
    if kumo:
        models["kumo"] = KumoTabular(
            classes, "large", rows=50_000, device="cuda"
        )
    if tabsil:
        models["tabsil"] = TabSil(classes, rows=50_000, device="cuda")
    return models
