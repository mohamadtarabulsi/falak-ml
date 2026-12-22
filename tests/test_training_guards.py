# SPDX-License-Identifier: SUL-1.0
"""Exercise learned state and precision at the model boundary."""

import dataclasses
import functools
import pathlib

import numpy as np
import pytest
from sklearn import dummy
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing
from sklearn import tree

from falak_ml import _arrays
from falak_ml import dataset
from falak_ml import training

_EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"
_FEATURES = ("signal", "activity")


def _history() -> dataset.Dataset:
    return dataset.read_csv(_EXAMPLES / "observations.csv", features=_FEATURES)


@pytest.mark.parametrize(
    "feature,target", [(" signal", "target"), ("signal", "target\n")]
)
def test_direct_input_names_must_be_valid(feature: str, target: str) -> None:
    """Names in memory must obey the same rules as CSV headers."""
    data = dataclasses.replace(
        _history(), features=(feature, "activity"), target=target
    )
    with pytest.raises(ValueError, match="Column names"):
        training.evaluate(data)


@pytest.mark.parametrize("binding", ["method", "wrapped", "argument"])
def test_transformer_cannot_reuse_fitted_classifier(binding: str) -> None:
    """A tree fitted on all labels could recover held-out outcomes perfectly."""
    history = _history()
    learned = tree.DecisionTreeClassifier(random_state=42).fit(
        history.x, history.y
    )
    transform = learned.predict_proba
    if binding == "wrapped":
        transform = functools.partial(transform, check_input=True)
    elif binding == "argument":
        transform = functools.partial(type(learned).predict_proba, learned)
    model = pipeline.make_pipeline(
        preprocessing.FunctionTransformer(transform),
        linear_model.LogisticRegression(),
    )
    with pytest.raises(ValueError, match="Bound estimator methods"):
        training.evaluate(history, model=model)
    with pytest.raises(ValueError, match="Bound estimator methods"):
        training.refit(history, model=model)


@pytest.mark.parametrize(
    "value", [np.int64(2**53 + 1), np.int64(-(2**53 + 1)), np.uint64(2**64 - 1)]
)
def test_integer_loss_cannot_round_to_zero(value: np.integer) -> None:
    """A rounded estimate differs from every target by exactly one."""
    history = _history()
    targets = np.full(len(history.x), value, dtype=value.dtype)
    rounded = float(value)
    assert abs(int(value) - int(rounded)) == 1
    model = dummy.DummyRegressor(strategy="constant", constant=rounded)
    data = dataclasses.replace(history, y=targets)
    with pytest.raises(ValueError, match="precision loss in targets"):
        training.evaluate(data, task="regression", model=model)


def test_exact_large_integers_retain_their_value() -> None:
    """Above the consecutive integer range some values still fit exactly."""
    integers = np.array([2**53, 2**53 + 2, 2**63], dtype=np.uint64)
    result = _arrays.numeric(integers, (3,))
    assert result.dtype == np.float64
    assert list(map(int, result)) == list(map(int, integers))


def test_extended_precision_cannot_change_a_binary_label() -> None:
    """A value below one can round to exactly one in double precision."""
    value = np.nextafter(np.longdouble(1), np.longdouble(0))
    if float(value) != 1:
        pytest.skip("No extended precision on this platform")
    with pytest.raises(ValueError, match="round targets"):
        _arrays.numeric([value], (1,), "targets")


def test_masked_data_cannot_be_used_for_training() -> None:
    """The finite backing value of a missing measurement must stay hidden."""
    history = _history()
    features = np.ma.array(history.x, copy=True)
    features[0, 0] = np.ma.masked
    data = dataclasses.replace(history, x=features)
    with pytest.raises(ValueError, match="Masked entries.*features"):
        training.evaluate(data)


def test_masked_prediction_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model may return plausible probabilities underneath a mask."""
    saved = training.refit(_history())
    future = dataset.read_csv(
        _EXAMPLES / "future.csv", features=_FEATURES, target=None
    )
    outputs = np.ma.array(saved.model.predict_proba(future.x))
    outputs[0, :] = np.ma.masked
    monkeypatch.setattr(saved.model, "predict_proba", lambda _: outputs)
    with pytest.raises(ValueError, match="Masked entries.*probabilities"):
        saved.predict(future)


def test_masked_class_label_is_rejected() -> None:
    """A missing label makes the corresponding probability ambiguous."""
    saved = training.refit(_history(), model=dummy.DummyClassifier())
    future = dataset.read_csv(
        _EXAMPLES / "future.csv", features=_FEATURES, target=None
    )
    saved.model.classes_ = np.ma.array([0, 1], mask=[False, True])
    with pytest.raises(ValueError, match="Masked classifier labels"):
        saved.predict(future)


def test_reused_output_buffer_keeps_earlier_predictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second prediction can overwrite a view returned by the first."""
    saved = training.refit(
        _history(), task="regression", model=dummy.DummyRegressor()
    )
    future = dataset.read_csv(
        _EXAMPLES / "future.csv", features=_FEATURES, target=None
    )
    buffer = np.empty(1)

    def predict(features: np.ndarray) -> np.ndarray:
        buffer[:] = features[:, 0]
        return buffer

    monkeypatch.setattr(saved.model, "predict", predict)
    np.testing.assert_array_equal(saved.predict(future), future.x[:, 0])
