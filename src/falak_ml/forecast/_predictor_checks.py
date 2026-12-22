# SPDX-License-Identifier: SUL-1.0
"""Check the data given to a predictor."""

import pandas as pd

from falak_ml.forecast import _input_leaks
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _series_split
from falak_ml.forecast import trust
from falak_ml.forecast.data import DataSource


class Checks:
    """Checks that need only a predictor's declared inputs."""

    _config: fitting.Config
    _fit: fitting.Fit | None
    _state: fitting.Fit

    def check_inputs(self, data: DataSource) -> pd.DataFrame:
        """Finds known and past inputs that hold answers from the future.

        Every fit runs this check and issues a LeakageWarning for each
        problem. It compares the newest 400 rows of up to 200 series with
        targets up to one horizon away. A fitted predictor also checks the
        date functions of its models.

        Args:
            data: Training history in the same format as fit.

        Returns:
            One row per suspicious input. match says whether it repeats one
            target or combines several, as an average does. periods_ahead is
            the offset of that target, or of the latest one combined. series
            counts the matches out of those checked. unexplained is the share
            that stays open, so 0 is an exact match. An input with too few
            rows to look for averages and totals has a row with the match
            "not checked", which is no suspicion. Empty without findings,
            which doesn't prove that every input was known in time.
        """
        config, data = self._config.worded(data)
        data, _, apart = _series_split.split(config, data)
        history = apart.join(config.normalize(data))
        models = None if self._fit is None else self._fit.recipes
        return _input_leaks.scan(config, history, models, untested=True)

    def trust_report(
        self, test: DataSource | None = None, *, retrain: bool = True
    ) -> trust.TrustReport:
        """Checks the deployed blend for leaks, luck and bad ranges.

        Args:
            test: Rows of the next horizon with their outcomes, as for
                evaluate. Pass data that you haven't looked at yet, once.
            retrain: Whether to train again on shuffled answers and with
                other random seeds. This takes about as long as two fits.

        Returns:
            A report with one line per check. Print it to read it.
        """
        return trust.build(self._config, self._state, test, retrain)
