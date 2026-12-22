# SPDX-License-Identifier: SUL-1.0
"""Lists what a saved model can do, without opening it."""

import pathlib
import zipfile

from falak_ml._commands import _asking
from falak_ml._commands import _questions
from falak_ml.forecast import objects

_WORDS = {
    "Predictor": "a forecaster",
    "TablePredictor": "a model that predicts one column of a table",
    "SurvivalPredictor": "a model of when something happens",
    "Recommender": "lists of what each customer should see next",
    "GroupFinder": "groups of rows that are alike",
    "UpliftPredictor": "a model of who reacts to a treatment",
}
_NEW = {
    "Predictor": "What comes next? Forecasts again from newer data",
    "TablePredictor": "What does it predict for new rows?",
    "SurvivalPredictor": "When will it happen to new rows?",
    "Recommender": "What should these customers see next?",
    "GroupFinder": "Which group do new rows belong to?",
    "UpliftPredictor": "Which new rows should be treated?",
}
_CHECKED = ("Predictor", "TablePredictor", "")


def _kind(path: pathlib.Path) -> str:
    """Names the class of the model, or nothing if the file doesn't say."""
    if path.suffix in (".joblib", ".pkl", ".onnx"):
        return ""
    if zipfile.is_zipfile(path):
        return "Predictor"
    return objects.class_name(path) if objects.stored(path) else ""


def overview(path: pathlib.Path) -> _questions.Overview:
    """Says what a model file holds and what to do with it.

    Args:
        path: File from Falak ML, joblib or pickle, or an ONNX forecaster.

    Returns:
        A line about the model and the questions, the likeliest first.
    """
    kind, file = _kind(path), str(path)
    # A forecaster is plain data. Any other file can run code when opened.
    trust = () if kind == "Predictor" else ("--trusted",)
    questions = []
    if kind in _NEW:
        blank = _asking.Blank("Which file holds the new rows?", "file")
        command = ("use", file, "--new", blank, *trust)
        questions.append(_asking.Question(_NEW[kind], command))
    if kind in _CHECKED:
        blank = _asking.Blank("Which file holds rows with answers?", "file")
        questions.append(
            _asking.Question(
                "Is it still right? Needs later rows with the answers",
                ("check-model", file, blank, *trust),
            )
        )
    if kind:
        questions.append(
            _asking.Question(
                "What did it find? Shows its report", ("use", file, *trust)
            )
        )
    questions.append(_questions.ELSE)
    words = _WORDS.get(kind, f"a saved result ({kind})" if kind else "a model")
    return _questions.Overview([f"This is {words}."], questions)
