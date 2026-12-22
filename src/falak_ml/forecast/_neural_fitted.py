# SPDX-License-Identifier: SUL-1.0
"""Runs neural panel forecasts using frozen weights."""

from __future__ import annotations

from collections import abc
import dataclasses
import os
from typing import Any, TYPE_CHECKING

import pandas as pd

from falak_ml.forecast._types import ForecasterBase
from falak_ml.forecast import _joint_neural_data as datasets
from falak_ml.forecast import _neural_windows as windows
from falak_ml.forecast._neural_windows import backend as _backend
from falak_ml.forecast import _neural_sampling as sampling
from falak_ml.forecast.data import DataSource
from falak_ml.forecast import _neural_panel as pooled
from falak_ml.forecast import _ragged
from falak_ml.forecast import _neural_reports as reports
from falak_ml.forecast import _neural_transfer
from falak_ml.forecast import objects
from falak_ml.forecast.neural_dataset import NeuralPredictionDataset

VERSION = pooled.VERSION

if TYPE_CHECKING:
    from falak_ml.forecast.neural import _Neural


@dataclasses.dataclass(frozen=True, eq=False)
class FittedNeural(
    _neural_transfer.FineTuningMixin, windows.RollMixin, ForecasterBase
):
    """Frozen neural forecaster with a release boundary for backtesting.

    Attributes:
        recipe: Architecture and training settings.
        freq: Training frequency.
        known: Covariate schema in model input order.
        cutoff: Latest training release time, in UTC without a time zone.
        training: Epoch diagnostics, absent on inference-only reload.
    """

    recipe: _Neural
    freq: str
    known: tuple[str, ...]
    cutoff: pd.Timestamp
    _network: object = dataclasses.field(repr=False)
    training: windows.Training | None = None
    _fields: _ragged.Schema | None = None

    def __setstate__(self, state):
        """Opens object files from before networks scaled their inputs."""
        # pylint: disable-next=import-outside-toplevel
        from falak_ml.forecast import _neural_scaling

        self.__dict__.update(state)
        _neural_scaling.adopt(self._network, self.recipe, self.fields)

    @property
    def fields(self) -> _ragged.Schema:
        """Returns the fitted order of known, past and static inputs."""
        return self._fields or _ragged.Schema(self.freq, self.known, (), (), ())

    def future_frame(
        self, history: DataSource, *, horizon: int
    ) -> pd.DataFrame:
        """Lists all required dates, including gaps up to a common origin."""
        return pooled.plan(self, history, horizon)[1]

    def predict(
        self,
        history: DataSource,
        *,
        horizon: int,
        future: DataSource | None = None,
        bridge: bool = False,
    ) -> pd.DataFrame:
        """Predicts from a common issue date with optional known features.

        Args:
            history: Recent rows of the series to forecast.
            horizon: Periods after the latest last date of any series.
            future: Known features for the rows of future_frame.
            bridge: Also return the dates between the end of a series that
                stopped early and the common issue date.

        Returns:
            One prediction per series and date.
        """
        return self._forecast(
            history, horizon, future, bridge, _backend().predict
        )

    def prediction_dataset(
        self,
        history: DataSource,
        *,
        horizon: int,
        future: DataSource | None = None,
    ) -> NeuralPredictionDataset:
        """Prepares checked inference batches including each series' bridge."""
        return NeuralPredictionDataset.prepare(self, history, horizon, future)

    def predict_from_dataset(
        self,
        dataset: NeuralPredictionDataset,
        *,
        batch_size: int | None = None,
        output: str = "point",
    ) -> pd.DataFrame:
        """Forecasts with precomputed inputs and a bounded batch of series.

        Args:
            dataset: Reusable inputs created by prediction_dataset().
            batch_size: Series per batch. Defaults to the training batch size.
            output: "point", "parameters" or "quantiles" as supported by the
                fitted likelihood.
        """
        if not isinstance(dataset, NeuralPredictionDataset):
            raise TypeError("Use prediction_dataset() to prepare inputs")
        if output not in ("point", "parameters", "quantiles"):
            raise ValueError("Choose point, parameters or quantiles")
        if output == "quantiles" and self.recipe.likelihood != "quantile":
            raise ValueError("Train with likelihood='quantile'")
        if output == "parameters" and self.recipe.likelihood in (
            None,
            "quantile",
        ):
            raise ValueError("Train with a parametric likelihood")

        def inference(grid):
            if output == "quantiles":
                return _backend().quantiles(self.recipe, self._network, grid)
            return _backend().predict(
                self.recipe,
                self._network,
                grid,
                parameters=output == "parameters",
            )

        return dataset.predict(self, inference, batch_size)

    def _forecast(self, history, horizon, future, bridge, inference, **kwargs):
        return pooled.predict(
            self,
            history,
            horizon,
            future,
            lambda grid: inference(self.recipe, self._network, grid, **kwargs),
            bridge,
        )

    def predict_parameters(
        self,
        history: DataSource,
        *,
        horizon: int,
        future: DataSource | None = None,
        bridge: bool = False,
    ) -> pd.DataFrame:
        """Returns conditional parameters along the point forecast path."""
        if self.recipe.likelihood in (None, "quantile"):
            raise ValueError("Train with a parametric likelihood")
        return self._forecast(
            history,
            horizon,
            future,
            bridge,
            _backend().predict,
            parameters=True,
        )

    def predict_quantiles(
        self,
        history: DataSource,
        *,
        horizon: int,
        future: DataSource | None = None,
        bridge: bool = False,
    ) -> pd.DataFrame:
        """Returns trained conditional quantiles along the median trajectory."""
        if self.recipe.likelihood != "quantile":
            raise ValueError("Train with likelihood='quantile'")
        return self._forecast(
            history, horizon, future, bridge, _backend().quantiles
        )

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Forecasts from a new context without refitting any parameters."""
        grid, network = self.prepare_network(history, future, freq=freq)
        return _backend().predict(self.recipe, network, grid)

    def prepare_network(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> tuple[Any, Any]:
        """Prepares the input panel and evaluation network for one origin."""
        if self.recipe.output_chunk_shift:
            raise ValueError("Use predict for a shifted neural model")
        grid = datasets.block_grid(
            self.recipe, history, future, freq, self.fields
        )
        # Delayed labels require filling earlier dates before the origin.
        origin = future.attrs.get("forecast_origin", grid.keys["ds"].min())
        if origin <= self.cutoff:
            raise ValueError("Prediction must follow the training cutoff")
        return grid, self._network

    def predict_samples(
        self,
        history: DataSource,
        *,
        horizon: int,
        future: DataSource | None = None,
        num_samples: int = 1000,
        quantiles: abc.Sequence[float] | None = None,
        seed: int = 0,
        bridge: bool = False,
    ) -> pd.DataFrame:
        """Simulates trajectories or marginal quantiles at a shared origin."""
        if self.recipe.likelihood is None and not self.recipe.dropout:
            raise ValueError("Sampling requires a likelihood or dropout model")
        sampler = sampling.Sampler.create(num_samples, quantiles, seed, 0)
        return pooled.predict(
            self,
            history,
            horizon,
            future,
            sampler.batches(_backend(), self.recipe, self._network),
            bridge,
        )

    def report(
        self,
        history: DataSource,
        *,
        horizon: int,
        future: DataSource | None = None,
    ) -> reports.NeuralReport:
        """Traces attention and any feature selection during prediction."""
        return reports.capture(
            self, self._network, history, horizon, future, _backend().predict
        )

    @objects.writes
    def save(
        self, path: str | os.PathLike[str], *, data_only: bool = False
    ) -> None:
        """Writes JSON metadata and numeric arrays to an NPZ file."""
        with objects.fallback(self, path, data_only):
            pooled.save(self, self._network, path, VERSION)
