# SPDX-License-Identifier: SUL-1.0
"""Move a fitted predictor to new observations or new series."""

import copy
import dataclasses
import typing

from falak_ml.forecast import _backup_model
from falak_ml.forecast import _missing_inputs
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _predictor_transfer as moves
from falak_ml.forecast import _short_series
from falak_ml.forecast.data import DataSource


class Updates:
    """Operations that replace a predictor's history after fitting."""

    _config: fitting.Config
    _fit: fitting.Fit | None
    _state: fitting.Fit

    @_backup_model.paired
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
        # The validation rows still belong to the original series.
        objective = self._config.objective.extended(
            state.history, self._config.freq
        )
        config = dataclasses.replace(self._config, objective=objective)
        # pylint: disable-next=protected-access
        result._config, result._fit = config, state
        return result

    @_backup_model.paired
    def update(self, data: DataSource, *, refit: bool = False) -> typing.Self:
        """Advances all lag states with contiguous releases from every ID.

        With max_gap, new rows can omit targets within the same limit.
        An input listed in missing_inputs can be missing. The main model
        then uses the average of that series.
        Supply the training weight column if configured.
        Set refit=True to also retrain on the enlarged history. The original
        weights and validation results stay fixed until the next fit.
        """
        if not isinstance(refit, bool):
            raise ValueError("refit must be a boolean")
        data = _missing_inputs.completed(
            self._config, _short_series.panel(self._state), data
        )
        self._fit = moves.advance(self._config, self._state, data, refit)
        return self

    @_backup_model.paired
    def refit_full(self) -> typing.Self:
        """Retrains all candidates on stored history with the same weights."""
        fit = self._state
        members = moves.refit(self._config, fit, fit.history)
        self._fit = dataclasses.replace(fit, members=members)
        return self
