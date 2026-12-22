# SPDX-License-Identifier: SUL-1.0
"""Keeps a wrapped regression trained while its history grows."""

import dataclasses
import functools

import pandas as pd

from falak_ml.forecast import _output
from falak_ml.forecast import _transformed_regression as transformed
from falak_ml.forecast import fitted
from falak_ml.forecast._predictor_local import LocalMember
from falak_ml.forecast.encoders import _Encoded
from falak_ml.forecast.encoders import FittedEncoder
from falak_ml.forecast.regression import _Regression
from falak_ml.forecast.transforms import _Transform

_KEYS = ["unique_id", "ds"]


@dataclasses.dataclass(frozen=True, eq=False)
class TrainedMember(LocalMember):
    """Forecasts from released history with a regression trained only once.

    Attributes:
        model: Trained regression with its target transforms, if any.
        encoder: Date features scaled on the training rows, if any.
    """

    model: fitted.FittedRegression | transformed.TransformedRegression = (
        dataclasses.field(kw_only=True, repr=False)
    )
    encoder: FittedEncoder | None = dataclasses.field(kw_only=True)

    def _encoded(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Adds the date features on the scale of the training rows."""
        return rows if self.encoder is None else self.encoder.transform(rows)

    def transfer(self, history: pd.DataFrame) -> "TrainedMember":
        """Starts new series with their own lags and target scale."""
        result = super().transfer(history)
        model = self.model.transfer(self._encoded(history))
        return dataclasses.replace(result, model=model)

    def _call(
        self, history: pd.DataFrame, future: pd.DataFrame
    ) -> functools.partial:
        """Forecasts from the trained model instead of fitting the recipe."""
        return functools.partial(self._forecast, history, future)

    def _forecast(self, history, future):
        """Rebuilds the lags from history and keeps the coefficients."""
        model = self.model.subset(self._ids)
        model = model.replace_history(self._encoded(history))
        rows = None
        if self.known or self.encoder is not None:
            rows = self._encoded(future.drop(columns="y", errors="ignore"))
        raw = model.predict(future["ds"].nunique(), future=rows)
        return _output.aligned(future[_KEYS], raw)


def _parts(recipe) -> tuple:
    """Returns the date features, target transforms and innermost model."""
    encoder = transform = None
    if isinstance(recipe, _Encoded):
        encoder, recipe = recipe.encoder, recipe.model
    if isinstance(recipe, _Transform):
        transform, recipe = recipe, recipe.model
    return encoder, transform, recipe


def supports(recipe) -> bool:
    """Returns whether a recipe is a regression with something around it."""
    encoder, transform, model = _parts(recipe)
    return isinstance(model, _Regression) and (
        encoder is not None or transform is not None
    )


def fit(config, recipe, history: pd.DataFrame) -> TrainedMember:
    """Trains on the same rows as the recipe does in validation."""
    encoder, transform, model = _parts(recipe)
    if transform is not None:
        model = dataclasses.replace(transform, model=model)
    rows, known = history, config.known
    if encoder is not None:
        encoder = encoder.fit(history, freq=config.freq)
        rows = encoder.transform(history, past=True)
        if not known:
            # Dates are known in advance, so they hold back no example.
            rows["known_at"] = rows["ds"].min()
        known = (*known, *encoder.columns)
    return TrainedMember(
        recipe,
        history,
        config.horizon,
        config.freq,
        known=config.known,
        model=fitted.fit_regression(
            rows, model, horizon=config.horizon, freq=config.freq, known=known
        ),
        encoder=encoder,
    )
