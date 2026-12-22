# SPDX-License-Identifier: SUL-1.0
"""Move a fitted predictor to new observations or new series."""

import copy
import dataclasses
import typing

from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _predictor_transfer as moves
from falak_ml.forecast.data import DataSource


class Updates:
    """Operations that replace a predictor's history after fitting."""

    _config: fitting.Config
    _fit: fitting.Fit | None
    _state: fitting.Fit

    def transfer(
        self, history: DataSource, *, use_source_calibration: bool = False
    ) -> typing.Self:
        """Returns a predictor for unseen IDs without refitting the models.

        Set use_source_calibration to pool source errors for new series.
        """
        result = copy.copy(self)
        state = moves.start(
            self._config, self._state, history, use_source_calibration
        )
        config = self._config.scaled(state.history)
        # pylint: disable-next=protected-access
        result._config, result._fit = config, state
        return result

    def update(self, data: DataSource, *, refit: bool = False) -> typing.Self:
        """Advances all lag states with contiguous releases from every ID.

        With max_gap, new rows can omit targets within the same limit.
        Supply the training weight column if configured.
        Set refit=True to also retrain on the enlarged history. The original
        weights and validation results stay fixed until the next fit.
        """
        if not isinstance(refit, bool):
            raise ValueError("refit must be a boolean")
        self._fit = moves.advance(self._config, self._state, data, refit)
        return self

    def refit_full(self) -> typing.Self:
        """Retrains all candidates on stored history with the same weights."""
        fit = self._state
        members = moves.refit(self._config, fit, fit.history)
        self._fit = dataclasses.replace(fit, members=members)
        return self
