# SPDX-License-Identifier: SUL-1.0
"""Types shared by the signatures of the forecasting API."""

from collections import abc
import os
from typing import Any, Protocol, TYPE_CHECKING, TypeAlias

import pandas as pd

Path: TypeAlias = str | os.PathLike[str]
# Predictor also takes a pandas offset, such as CustomBusinessDay.
Freq: TypeAlias = str | int | pd.offsets.BaseOffset


class Forecaster(Protocol):
    """Forecasts each row of a future table from the rows before it.

    The result has unique_id, ds and prediction, plus sample or quantile for
    a distribution. Your own functions can use other names for the tables.
    """

    # pylint: disable-next=missing-function-docstring
    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, /, *, freq: str
    ) -> pd.DataFrame: ...


class ExplainedForecaster(Forecaster, Protocol):
    """A forecaster that can also split its forecast into parts."""

    def components(
        self, history: pd.DataFrame, future: pd.DataFrame, /, *, freq: str
    ) -> pd.DataFrame:
        """Returns every contribution per series and date."""


# Our own models name this base for type checkers only. It lets a checker see
# that a dictionary of two kinds of models holds forecasters.
if TYPE_CHECKING:
    ForecasterBase = Forecaster
else:
    ForecasterBase = object

Forecasters: TypeAlias = abc.Mapping[str, Forecaster]
# A recipe that turns keyword settings into a forecaster.
Factory: TypeAlias = abc.Callable[..., Forecaster]
# Optuna is optional, so its trials and studies have no static type here.
Suggest: TypeAlias = abc.Callable[[Any], Forecaster]
# Called with the family, or None for a plain suggest, and an integer seed.
SamplerFactory: TypeAlias = abc.Callable[[str | None, int], Any]
# Called with the candidate name, the family and the frozen trial.
OnTrial: TypeAlias = abc.Callable[[str, str | None, Any], object]


class ArrowTable(Protocol):
    """An Arrow table or record batch, or a Polars DataFrame."""

    @property
    def schema(self) -> Any: ...

    def __arrow_c_stream__(self, requested_schema: Any = None) -> object: ...


class LazyTable(Protocol):
    """A Polars LazyFrame."""

    def collect(self) -> Any: ...

    def collect_schema(self) -> Any: ...
