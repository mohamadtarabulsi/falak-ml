# SPDX-License-Identifier: SUL-1.0
"""Sets aside series that cannot follow the usual path through a predictor."""

import dataclasses

import pandas as pd

from falak_ml.forecast import _ended
from falak_ml.forecast import _short_series
from falak_ml.forecast.data import DataSource


@dataclasses.dataclass(frozen=True)
class Apart:
    """Series outside the shared history, if their options are set.

    Attributes:
        short: Series below min_history, which only receive forecasts.
        ended: Rows of series that stopped early, which only join training
            and past windows.
    """

    short: _short_series.ShortSeries | None
    ended: pd.DataFrame | None

    def join(self, history: pd.DataFrame) -> pd.DataFrame:
        """Adds the ended series to a normalized history."""
        if self.ended is None:
            return history
        return _short_series.join(history, self.ended)


def together(fit) -> pd.DataFrame:
    """Returns the stored rows of every series, short and ended included."""
    return Apart(fit.short, fit.ended).join(_short_series.panel(fit))


def split(
    config, data: DataSource, tuning_data: DataSource | None = None
) -> tuple[DataSource, DataSource | None, Apart]:
    """Returns training and tuning rows of the remaining series, then others."""
    data, tuning_data, ended = _ended.split(config, data, tuning_data)
    data, tuning_data, short = _short_series.split(config, data, tuning_data)
    return data, tuning_data, Apart(short, ended)
