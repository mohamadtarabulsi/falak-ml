# SPDX-License-Identifier: SUL-1.0
"""Runs pretrained table models, which read the training rows as examples."""

import contextlib
import copy
import functools
import importlib
import importlib.util
from typing import Any
import warnings

import numpy as np
import pandas as pd
from sklearn import base

from falak_ml.forecast import _chronos_source

_SIZES = ("small", "medium", "large")
# TabICL can't remember examples of more classes. Kumo gets very slow.
_MANY_CLASSES = 10
# Rows to predict at once. More don't fit the caches of a processor.
_BATCH = 1000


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


def _quick_cpu(device: str) -> bool:
    """Returns whether 16-bit math makes a processor two times faster."""
    if device != "cpu":
        return False
    torch = importlib.import_module("torch")
    return _chronos_source.half_precision(torch, "cpu")


@contextlib.contextmanager
def _sixteen_bit(device: str):
    """Runs layers in 16 bit where that makes a processor faster."""
    torch = importlib.import_module("torch")
    quick = _quick_cpu(device)
    with (
        warnings.catch_warnings(),
        torch.autocast("cpu", torch.bfloat16, enabled=quick),
    ):
        # Norms with 32-bit weights only miss a shortcut.
        warnings.filterwarnings("ignore", message="Mismatch dtype")
        yield


def sample(answers: np.ndarray, classes: bool, most: int) -> np.ndarray:
    """Picks at most the given number of rows, in equal class shares."""
    order = np.random.default_rng(0).permutation(len(answers))
    if classes:
        # Going through every class at the same pace keeps their shares.
        mixed = pd.Series(answers[order])
        groups = mixed.groupby(mixed)
        pace = (groups.cumcount() + 0.5) / groups.transform("size")
        order = order[np.argsort(pace.to_numpy(), kind="stable")]
    return np.sort(order[:most])


class InContext(base.BaseEstimator):
    """Keeps training rows as examples instead of adjusting any weights."""

    classes: bool
    rows: int | None
    skip: tuple[str, ...]
    # Whether the last fit had room for every row.
    complete_: bool
    # Whether predictions reuse what was computed from the examples.
    remembers_: bool

    def fit(self, inputs: pd.DataFrame, answers: np.ndarray) -> "InContext":
        """Reads the examples once, so that predictions are quick."""
        answers = np.asarray(answers)
        most = len(answers) if self.rows is None else self.rows
        chosen = sample(answers, self.classes, most)
        used = inputs.columns.difference(self.skip, sort=False)
        self.inputs_ = inputs[used].iloc[chosen].reset_index(drop=True)
        self.answers_ = answers[chosen]
        if self.classes:
            self.classes_ = np.unique(self.answers_)
        self.complete_ = len(chosen) == len(answers)
        self.remembers_ = self._remembers()
        self.model_ = self._read()
        return self

    def forget(self) -> None:
        """Frees what was computed from the examples until it is needed."""
        self.__dict__.pop("model_", None)

    def __getstate__(self) -> dict[str, Any]:
        """Saves the examples without the weights or what they computed."""
        state = dict(super().__getstate__())
        state.pop("model_", None)
        return state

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
        if "model_" not in self.__dict__:
            self.model_ = self._read()
        inputs = inputs[self.inputs_.columns]
        starts = range(0, max(len(inputs), 1), _BATCH)
        return np.concatenate(
            [self._forward(inputs.iloc[at : at + _BATCH]) for at in starts]
        )

    def _remembers(self) -> bool:
        """Returns whether the examples are read once for all predictions."""
        return True

    def _read(self) -> Any:
        """Returns a model that has read the examples."""
        raise NotImplementedError

    def _forward(self, inputs: pd.DataFrame) -> np.ndarray:
        """Predicts one batch the way scikit-learn models do."""
        method = "predict_proba" if self.classes else "predict"
        found = getattr(self.model_, method)(inputs)
        return np.asarray(found, dtype=float)


class KumoTabular(InContext):
    """NVIDIA Kumo Tabular, released under the OpenMDW 1.1 license."""

    def __init__(
        self,
        classes: bool,
        size: str = "small",
        members: int = 8,
        rows: int | None = None,
        device: str = "cpu",
        skip: tuple[str, ...] = (),
    ):
        """Chooses the weights and how many views of the table to average.

        Args:
            classes: Whether to predict classes instead of numbers.
            size: small, medium or large. Larger ones are more accurate and
                need a GPU on all but tiny tables.
            members: Shuffled views of the columns to average.
            rows: Most examples to read, picked at random. All by default.
            device: Where to run, such as cpu or cuda.
            skip: Input columns to leave out, as each one takes time.
        """
        self.classes = classes
        self.size = size
        self.members = members
        self.rows = rows
        self.device = device
        self.skip = skip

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

    def _read(self) -> Any:
        if self.size not in _SIZES:
            raise ValueError(f"Expected size in {_SIZES}")
        sdm = _import("sdm")
        torch = importlib.import_module("torch")
        task = "classification" if self.classes else "regression"
        # Copies share the weights, but each remembers its own examples.
        model = copy.copy(_kumo(task, self.size, self.device))
        answers = pd.DataFrame({"answer": self.answers_})
        if self.classes:
            answers = answers.astype(str).astype("category")
        with _sixteen_bit(self.device):
            model.fit(
                self._table(sdm, self.inputs_),
                self._table(sdm, answers),
                num_estimators=self.members,
                # The same rows must get the same answer every time.
                generator=torch.Generator(self.device).manual_seed(0),
            )
        return model

    def _forward(self, inputs: pd.DataFrame) -> np.ndarray:
        """Predicts new rows from the examples that were read."""
        with _sixteen_bit(self.device):
            result = self.model_.predict(self._table(_import("sdm"), inputs))
        values = result.numerical.cpu().float().numpy()
        values = values.reshape(len(inputs), -1).astype(float)
        if not self.classes:
            return values.mean(axis=1)
        names = result.columns["numerical"]
        values = values[:, [names.index(str(x)) for x in self.classes_]]
        return values / values.sum(axis=1, keepdims=True)


class TabSil(InContext):
    """TabSil 1.5, released under the Apache 2.0 license."""

    def __init__(
        self,
        classes: bool,
        members: int = 8,
        rows: int | None = None,
        device: str = "cpu",
        skip: tuple[str, ...] = (),
    ):
        """Chooses how many views of the table to average.

        Args:
            classes: Whether to predict classes instead of numbers.
            members: Differently prepared views of the table to average.
            rows: Most examples to read, picked at random. All by default.
            device: Where to run, such as cpu or cuda.
            skip: Input columns to leave out, as each one takes time.
        """
        self.classes = classes
        self.members = members
        self.rows = rows
        self.device = device
        self.skip = skip

    def _read(self) -> Any:
        tabsil = _import("tabsil")
        kind = (
            tabsil.TabSilClassifier if self.classes else tabsil.TabSilRegressor
        )
        named = self.inputs_.select_dtypes("category").columns
        places = self.inputs_.columns.get_indexer(named)
        return kind(
            n_estimators=self.members,
            categorical_features_indices=[*places],
            device=self.device,
        ).fit(self.inputs_, self.answers_)


class TabICL(InContext):
    """TabICL v2, released under the BSD 3-clause license."""

    def __init__(
        self,
        classes: bool,
        members: int = 1,
        rows: int | None = None,
        device: str = "cpu",
        skip: tuple[str, ...] = (),
    ):
        """Chooses how many views of the table to average.

        Args:
            classes: Whether to predict classes instead of numbers.
            members: Differently prepared views of the table to average.
            rows: Most examples to read, picked at random. All by default.
            device: Where to run, such as cpu or cuda.
            skip: Input columns to leave out, as each one takes time.
        """
        self.classes = classes
        self.members = members
        self.rows = rows
        self.device = device
        self.skip = skip

    def _remembers(self) -> bool:
        return not self.classes or len(self.classes_) <= _MANY_CLASSES

    def _read(self) -> Any:
        tabicl = _import("tabicl")
        kind = (
            tabicl.TabICLClassifier if self.classes else tabicl.TabICLRegressor
        )
        quick = _quick_cpu(self.device)
        # The step for columns needs all digits, or marks next to -100 vanish.
        steps = {"COL_CONFIG": False, "ROW_CONFIG": quick, "ICL_CONFIG": quick}
        config = {name: {"use_amp": use} for name, use in steps.items()}
        return kind(
            n_estimators=self.members,
            device=self.device,
            kv_cache=self.remembers_,
            random_state=0,
            inference_config=config if quick else None,
        ).fit(self.inputs_, self.answers_)


def _found(library: str) -> bool:
    return importlib.util.find_spec(library) is not None


def _on_gpu() -> bool:
    return importlib.import_module("torch").cuda.is_available()


def installed(
    classes: int, skip: tuple[str, ...] = ()
) -> dict[str, base.BaseEstimator]:
    """Returns the pretrained models that suit this computer, best first.

    Without a GPU only the smaller ones run, on at most 10,000 examples.

    Args:
        classes: Number of classes, or zero to predict numbers.
        skip: Input columns to leave out, as each one takes time.
    """
    libraries = {"kumo": "sdm", "tabicl": "tabicl", "tabsil": "tabsil"}
    found = [name for name, key in libraries.items() if _found(key)]
    if not found:
        return {}
    kind = bool(classes)
    if _on_gpu():
        shared = {"rows": 50_000, "device": "cuda", "skip": skip}
        models = {
            "kumo": KumoTabular(kind, "large", **shared),
            "tabicl": TabICL(kind, members=8, **shared),
            "tabsil": TabSil(kind, **shared),
        }
    else:
        shared = {"rows": 10_000, "skip": skip}
        models = {
            "kumo": KumoTabular(kind, members=1, **shared),
            "tabicl": TabICL(kind, **shared),
        }
    if classes > _MANY_CLASSES:
        models["kumo"] = models.pop("kumo")
    return {name: model for name, model in models.items() if name in found}
