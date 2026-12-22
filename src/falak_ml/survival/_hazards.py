# SPDX-License-Identifier: SUL-1.0
"""Turns a classifier into a model of when something happens.

Each row becomes one line per period in which it was watched. The classifier
learns whether the event happens in that period, given that it hasn't
happened before. Rows still running simply stop contributing lines.
"""

import numpy as np
import pandas as pd
from sklearn import base
from sklearn import pipeline
from sklearn.utils import validation

from falak_ml.forecast import _processors
from falak_ml.survival import _periods

_TIME = "(period)"
_LINES = 200_000
_BATCH = 200_000


def _lines(inputs: pd.DataFrame, rows, periods) -> pd.DataFrame:
    """Repeats inputs for each period and adds the period as an input."""
    table = inputs.iloc[rows].reset_index(drop=True)
    return table.assign(**{_TIME: np.asarray(periods, float)})


def _options(classifier, weights: np.ndarray, rows: np.ndarray) -> dict:
    """Names the weights as the classifier or its last step expects them."""
    prefix, last = "", classifier
    if isinstance(classifier, pipeline.Pipeline):
        prefix, last = f"{classifier.steps[-1][0]}__", classifier.steps[-1][1]
    if not validation.has_fit_parameter(last, "sample_weight"):
        raise ValueError(
            f"{type(last).__name__} ignores sample weights, which are needed "
            "to learn from rows still running. Choose another classifier"
        )
    options = {f"{prefix}sample_weight": weights}
    if validation.has_fit_parameter(last, "groups"):
        options[f"{prefix}groups"] = rows
    return options


class DiscreteTime(base.BaseEstimator):
    """Predicts the chance of the event period by period."""

    def __init__(self, classifier: base.BaseEstimator, periods: int = 30):
        self.classifier = classifier
        self.periods = periods

    def fit(self, inputs: pd.DataFrame, rows: np.ndarray) -> "DiscreteTime":
        """Trains the classifier on rows split into periods."""
        self.periods_ = _periods.Periods(rows, self.periods)
        pairs = self.periods_.expand(rows)
        weights = pairs.share.copy()
        kept = np.arange(len(weights))
        quiet = np.flatnonzero(~pairs.happened)
        room = max(_LINES - pairs.happened.sum(), len(rows))
        if len(quiet) > room:
            # Lines without the event are many and alike. A sample with
            # larger weights keeps the chances unchanged.
            chosen = np.random.default_rng(0).choice(quiet, room, False)
            weights[chosen] *= len(quiet) / room
            kept = np.sort(np.append(np.flatnonzero(pairs.happened), chosen))
        row = pairs.row[kept]
        self.classifier_ = base.clone(self.classifier).fit(
            _lines(inputs, row, pairs.period[kept]),
            pairs.happened[kept].astype(int),
            **_options(self.classifier, weights[kept], row),
        )
        return self

    def predict_survival(
        self, inputs: pd.DataFrame, times: np.ndarray
    ) -> np.ndarray:
        """Returns the chance that the event hasn't happened by each time."""
        count = len(self.periods_.ends)
        size = max(1, _BATCH // count)
        curves = np.empty((len(inputs), len(times)))
        for start in range(0, len(inputs), size):
            part = inputs.iloc[start : start + size]
            rows = np.repeat(np.arange(len(part)), count)
            periods = np.tile(np.arange(count), len(part))
            lines = _lines(part, rows, periods)
            with _processors.predicting(self.classifier_, lines.size):
                chances = self.classifier_.predict_proba(lines)[:, 1]
            curves[start : start + size] = self.periods_.survival(
                chances.reshape(len(part), count), times
            )
        return curves
