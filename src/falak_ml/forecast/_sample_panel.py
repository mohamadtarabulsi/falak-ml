# SPDX-License-Identifier: SUL-1.0
"""Validate distribution requests and align simulated panels by date."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _validation


@dataclasses.dataclass(frozen=True)
class Sampling:
    """Common simulation parameters for independent per-series providers."""

    count: int
    levels: np.ndarray | None
    seed: int

    @classmethod
    def create(
        cls,
        num_samples: int,
        quantiles: abc.Sequence[float] | None,
        seed: int,
    ) -> "Sampling":
        """Validate all settings before fitting an estimator."""
        count = _validation.positive(num_samples, "num_samples")
        if (
            not isinstance(seed, (int, np.integer))
            or isinstance(seed, (bool, np.timedelta64))
            or seed < 0
        ):
            raise ValueError("Expected a nonnegative integer seed")
        return cls(count, _validation.levels(quantiles), int(seed))

    def format(self, panel: features.Panel, paths: np.ndarray) -> pd.DataFrame:
        """Reduce only the sample axis and restore the original key order."""
        expected = (len(panel.targets), panel.horizon, self.count)
        if paths.shape != expected or not np.isfinite(paths).all():
            raise ValueError("Expected finite draws for each series and lead.")
        values = paths.reshape(-1, self.count)
        if self.levels is None:
            column = "sample"
            labels = np.arange(self.count)
        else:
            column = "quantile"
            labels = self.levels
            values = np.quantile(values, labels, axis=1).T
        repeated = np.repeat(np.arange(len(values)), len(labels))
        frame = panel.keys.iloc[repeated].copy()
        frame[column] = np.tile(labels, len(values))
        frame["prediction"] = values.ravel()
        return frame.sort_index(kind="stable").reset_index(drop=True)
