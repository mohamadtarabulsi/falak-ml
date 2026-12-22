# SPDX-License-Identifier: SUL-1.0
"""Check that names of AutoGluon lead to calls that exist here."""

# Wrong calls are what these tests are about.
# pylint: disable=no-value-for-parameter,unexpected-keyword-arg

import inspect
import re

import pandas as pd
import pytest

from falak_ml import _other_names
from falak_ml import forecast
from falak_ml.tables import TablePredictor

_PAIRS = [
    (
        forecast.Predictor,
        _other_names.FORECAST_ARGUMENTS,
        _other_names.FORECAST_METHODS,
    ),
    (
        TablePredictor,
        _other_names.TABLE_ARGUMENTS,
        _other_names.TABLE_METHODS,
    ),
]
# Calls of other packages and models in the hints.
_ELSEWHERE = {"RandomizedSearchCV", "DecisionTreeClassifier", "deepcopy"}


@pytest.fixture(name="sales")
def _sales() -> pd.DataFrame:
    """Returns four weeks of one shop."""
    dates = pd.date_range("2025-01-06", periods=28)
    return pd.DataFrame({"unique_id": "a", "ds": dates, "y": range(28)})


@pytest.mark.parametrize("cls, arguments, methods", _PAIRS)
def test_every_hint_names_calls_that_exist(cls, arguments, methods):
    """Finds the methods and arguments in the text."""
    text = " ".join([*arguments.values(), *methods.values()])
    known = {*dir(cls), *dir(forecast), *_ELSEWHERE}
    assert set(re.findall(r"(\w+)\(", text)) <= known
    taken = {"random_state"}
    for name in dir(cls):
        if name == "__init__" or not name.startswith("_"):
            call = getattr(cls, name)
            if callable(call):
                taken |= inspect.signature(call).parameters.keys()
    assert set(re.findall(r"(\w+)=", text)) <= taken


@pytest.mark.parametrize("cls, arguments, methods", _PAIRS)
def test_no_hint_hides_a_name_that_exists(cls, arguments, methods):
    """Compares the names with those of the class."""
    del arguments
    assert not set(methods) & set(dir(cls))


def test_unknown_arguments_say_what_to_write(sales):
    """Passes the arguments of the other library."""
    with pytest.raises(TypeError, match="no prediction_length. Write horizon"):
        forecast.Predictor(prediction_length=7)
    predictor = forecast.Predictor(7)
    with pytest.raises(TypeError, match=r"fit has no num_val_windows.*windows"):
        predictor.fit(sales, num_val_windows=3)
    with pytest.raises(TypeError, match="coming rows"):
        predictor.predict(known_covariates=sales)
    with pytest.raises(TypeError, match="unexpected keyword argument 'spam'"):
        predictor.fit(sales, spam=3)
    with pytest.raises(TypeError, match="first value"):
        TablePredictor(label="y")
    with pytest.raises(TypeError, match="folds=8"):
        TablePredictor("y").fit(sales, num_bag_folds=8)


def test_unknown_methods_say_what_to_call():
    """Asks for methods of the other library."""
    with pytest.raises(AttributeError, match=r"predict_chances\(data\)"):
        _ = TablePredictor("y").predict_proba
    with pytest.raises(AttributeError, match="validation_predictions"):
        _ = forecast.Predictor(7).backtest_predictions
    with pytest.raises(AttributeError, match="no attribute 'spam'$"):
        _ = forecast.Predictor(7).spam
    assert not hasattr(TablePredictor("y"), "predict_proba")


@pytest.mark.parametrize(
    "preset, hint",
    [
        ("good_quality", 'Use "medium_quality"'),
        ("experimental_quality", 'Use "best"'),
        ("chronos2_ensemble", "docs/adapt.md"),
        ("bolt_tiny", r"chronos_model\(\)"),
        ("spam", r"\.$"),
        (3, r"\.$"),
    ],
)
def test_unknown_forecast_presets_name_the_closest(sales, preset, hint):
    """Passes the presets of the other library."""
    with pytest.raises(ValueError, match=hint):
        forecast.Predictor(2).fit(sales, preset=preset)


@pytest.mark.parametrize(
    "preset, hint",
    [("extreme_quality", 'Use "best"'), ("interpretable", "Tree"), (3, "best")],
)
def test_unknown_table_presets_name_the_closest(sales, preset, hint):
    """Passes the presets of the other library."""
    with pytest.raises(ValueError, match=hint):
        TablePredictor("y").fit(sales, preset=preset)
