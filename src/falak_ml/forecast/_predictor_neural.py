# SPDX-License-Identifier: SUL-1.0
"""Bind a frozen neural forecaster to an append-only predictor history."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _messy_text
from falak_ml.forecast import _neural_windows
from falak_ml.forecast import _sample_weights
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.neural import FittedNeural
from falak_ml.forecast.panel import _calendar

_KEYS = ["unique_id", "ds"]


@dataclasses.dataclass(frozen=True, eq=False)
class NeuralMember:
    """A network and normalized observations for one predictor deployment."""

    network: FittedNeural
    history: pd.DataFrame = dataclasses.field(repr=False)
    horizon: int
    _reserved: frozenset[str] = frozenset()

    @property
    def _ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.history["unique_id"].unique()))

    @property
    def _leads(self) -> tuple[int, ...]:
        return tuple(range(1, self.horizon + 1))

    @property
    def origin(self) -> pd.Timestamp:
        """Returns the first target date following the shared history."""
        return _calendar(self.history["ds"].max(), 2, self.network.freq)[-1]

    def validate(self) -> None:
        """Checks a restored history against fitted inputs and release times."""
        _validation.positive(self.horizon, "horizon")
        fields = self.network.fields
        if (
            fields.freq != self.network.freq
            or fields.known != self.network.known
            or fields.known_by_horizon
        ):
            raise ValueError("Inconsistent neural input schema")
        if (
            not isinstance(self.history, pd.DataFrame)
            or self.history.empty
            or not self.history.columns.is_unique
            or not set(_KEYS + ["y", "available_at"]).issubset(self.history)
        ):
            raise ValueError("Expected normalized neural history")
        frame = fields.history(self.history)
        keys = self.history[_KEYS].reset_index(drop=True)
        if not _messy_text.same_rows(frame[_KEYS], keys):
            raise ValueError("Expected sorted, normalized neural history")
        extra = set(self.history) - set(frame) - {_short_gaps.FILLED}
        if len(extra) > 1:
            raise ValueError("Unexpected columns in neural history")
        if extra:
            _sample_weights.align(self.history, frame, extra.pop())
        if not isinstance(self._reserved, frozenset) or any(
            not isinstance(key, str) or not key.strip()
            for key in self._reserved
        ):
            raise ValueError("Expected a set of reserved series names")
        if self._reserved.intersection(self._ids):
            raise ValueError("Transfer requires new, disjoint series IDs")
        cutoff = self.network.cutoff
        if (
            not isinstance(cutoff, pd.Timestamp)
            or cutoff.tz is not None
            or not cutoff < self.origin
        ):
            raise ValueError("Neural training cutoff must precede origin")
        recipe = self.network.recipe
        if frame.groupby("unique_id").size().min() < recipe.context:
            raise ValueError("Every series needs a full neural context")
        _neural_windows.check_targets(
            recipe.likelihood, frame["y"].to_numpy(dtype=float)
        )

    def _steps(self, horizon: int | None) -> int:
        count = self.horizon if horizon is None else horizon
        count = _validation.positive(count, "horizon")
        if count > self.horizon:
            raise ValueError("Requested horizon exceeds the fitted horizon")
        return count

    def make_future_dataframe(self, horizon: int | None = None) -> pd.DataFrame:
        """Builds one row per series and target date."""
        dates = _calendar(self.origin, self._steps(horizon), self.network.freq)
        return pd.MultiIndex.from_product(
            (self._ids, dates), names=_KEYS
        ).to_frame(index=False)

    def predict(
        self,
        horizon: int | None = None,
        *,
        future: DataSource | None = None,
    ) -> pd.DataFrame:
        """Forecasts in predictor order, using only released inputs."""
        self.validate()
        steps = self._steps(horizon)
        result = self.make_future_dataframe(steps)
        raw = self.network.predict(self.history, horizon=steps, future=future)
        if not raw[_KEYS].equals(result):
            raise ValueError("Neural forecasts do not match the expected grid")
        last = self.history.groupby("unique_id", sort=True)["y"].last()
        result["origin"] = self.origin
        result["horizon"] = np.tile(
            np.arange(1, steps + 1, dtype=np.int64), len(last)
        )
        result["reference"] = np.repeat(last.to_numpy(dtype=float), steps)
        result["prediction"] = raw["prediction"].to_numpy(dtype=float)
        if not np.isfinite(result["prediction"]).all():
            raise ValueError("Expected finite neural predictions")
        return result

    def update(self, data: pd.DataFrame) -> "NeuralMember":
        """Appends normalized observations without refitting the network."""
        if set(data) != set(self.history) or not data.columns.is_unique:
            raise ValueError("Expected the same columns for neural updates")
        starts = data.groupby("unique_id")["ds"].min()
        if tuple(starts.index) != self._ids or not starts.eq(self.origin).all():
            raise ValueError("Updates must start at origin for all series")
        frame = pd.concat([self.history, data], ignore_index=True)
        result = dataclasses.replace(
            self, history=frame.sort_values(_KEYS, ignore_index=True)
        )
        result.validate()
        return result

    def transfer(self, history: pd.DataFrame) -> "NeuralMember":
        """Reuses the network on disjoint IDs at the same or a later origin."""
        if set(history) != set(self.history):
            raise ValueError("Expected the same columns for neural transfer")
        result = dataclasses.replace(
            self,
            history=history.copy(),
            _reserved=self._reserved.union(self._ids),
        )
        result.validate()
        if result.origin < self.origin:
            raise ValueError("Transfer cannot move the forecast origin back")
        return result
