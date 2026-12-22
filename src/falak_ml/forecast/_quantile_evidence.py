# SPDX-License-Identifier: SUL-1.0
"""Report the past and later scores behind a chosen distribution."""

import pandas as pd

from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _predictor_selection as selection
from falak_ml.forecast import _quantile_candidates as candidates
from falak_ml.forecast import _quantile_holdout
from falak_ml.forecast import _quantile_search as trials
from falak_ml.forecast.anomalies import _Cutoff
from falak_ml.forecast.data import DataSource


class Evidence:
    """Scores of AutoQuantiles on validation rows and later outcomes."""

    _cutoff: pd.Timestamp
    _history: pd.DataFrame
    _issued: pd.DataFrame
    _policy: dict
    model_names: tuple[str, ...]

    def failed_models(self) -> pd.DataFrame:
        """Reports candidates excluded during fitting or refresh."""
        return errors.report(self._failures)

    def validation_predictions(
        self, *, models: selection.Models = None
    ) -> pd.DataFrame:
        """Returns released rolling forecasts, including out-of-fold blends."""
        requested = selection.resolve(self.model_names, models)
        rows = trials.validation(self._history, self._stack, self._cutoff)
        return candidates.ordered(rows, requested)

    def validation_scores(
        self, *, models: selection.Models = None, by: tuple[str, ...] = ()
    ) -> pd.DataFrame:
        """Rescores released validation rows by series, horizon or both."""
        rows = self.validation_predictions(models=models)
        return _quantile_holdout.rank(rows, self._policy, by, self._objective)

    def predictions(
        self,
        data: DataSource,
        *,
        models: selection.Models = None,
        as_of: _Cutoff | None = None,
    ) -> pd.DataFrame:
        """Pairs each requested forecast with its subsequently observed outcome.

        Supply exactly one row per forecast series and date with the realized y.
        If specified, as_of must be strictly after every outcome's release.
        """
        requested = selection.resolve(self.model_names, models)
        rows = candidates.ordered(self._issued, requested)
        return _quantile_holdout.observed(
            rows, data, self._options["freq"], as_of
        )

    def evaluate(
        self,
        data: DataSource,
        *,
        models: selection.Models = None,
        by: tuple[str, ...] = (),
        as_of: _Cutoff | None = None,
    ) -> pd.DataFrame:
        """Ranks frozen forecasts on actuals by series, horizon or both.

        Uses validation's loss, averaging and horizon weights. Zero-weight
        horizons are excluded from scores. No refitting or reselection occurs.
        """
        rows = self.predictions(data, models=models, as_of=as_of)
        return _quantile_holdout.rank(rows, self._policy, by, self._objective)
