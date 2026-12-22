# SPDX-License-Identifier: SUL-1.0
"""Fits a single neural network to an aligned vector of named targets."""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
from collections import abc
from typing import Any

import pandas as pd

from falak_ml.forecast import _joint_neural_data as datasets
from falak_ml.forecast import _joint_neural_weights as weights
from falak_ml.forecast import _neural_sampling as sampling
from falak_ml.forecast import _neural_windows as windows
from falak_ml.forecast._types import Forecaster, ForecasterBase
from falak_ml.forecast import neural_training
from falak_ml.forecast import objects
from falak_ml.forecast._neural_transfer import _recipe as update_recipe
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.neural import _Neural
from falak_ml.forecast.neural import neural

_LIKELIHOODS = frozenset({"dirichlet", "gaussian", "student_t"})


def _backend():
    windows.backend()
    return importlib.import_module("falak_ml.forecast._joint_neural_backend")


def _archive():
    windows.backend()
    return importlib.import_module("falak_ml.forecast._joint_neural_archive")


@dataclasses.dataclass(frozen=True)
class _Joint(ForecasterBase):
    """Fits on a fresh released panel at every evaluation origin."""

    recipe: _Neural

    def prepare_network(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> tuple[Any, Any]:
        """Builds the aligned grid and trains on just the supplied history."""
        grid = datasets.inputs(history, future, freq, self.recipe)
        model, _ = _backend().train(self.recipe, grid, history)
        return grid, model

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        grid, model = self.prepare_network(history, future, freq=freq)
        return _backend().predict(self.recipe, model, grid)

    def fit(
        self,
        data: DataSource,
        *,
        freq: str = "D",
        known: abc.Sequence[str] = (),
        static: abc.Sequence[str] = (),
        categorical: abc.Sequence[str] = (),
        past: abc.Sequence[str] = (),
        sample_weight: str | None = None,
        validation_data: DataSource | None = None,
        validation_weight: str | None = None,
        checkpoint: str | os.PathLike[str] | None = None,
        resume: bool | str = False,
        time_limit: float | None = None,
        callbacks: neural_training.Callbacks = (),
    ) -> FittedJointNeural:
        """Fits a joint model on the common released history.

        Use known for scheduled numeric covariates with known_at. Numeric
        past values become available with y. Numeric static and categorical
        columns must be constant within a target. For mixed features, call
        predict or predict_samples with the full observation history.

        Supply validation_data immediately after training with exactly
        validation_windows * block_size dates. Each weight argument names
        a column in its own frame. Joint densities need a single training
        weight per date. Validation MAE accepts per-component costs.

        Set resume to continue the fit saved in checkpoint, or to "auto" to
        start a new one if that file doesn't exist yet. After time_limit
        seconds training stops and returns the best complete epoch. The first
        epoch always finishes.
        """
        grid, frame, schema, key = weights.training(
            data,
            self.recipe,
            freq,
            known,
            static,
            categorical,
            past,
            sample_weight,
            validation_data,
            validation_weight,
        )
        model, training = _backend().train(
            self.recipe,
            grid,
            frame,
            freq=schema.signature,
            checkpoint=checkpoint,
            resume=resume,
            time_limit=time_limit,
            callbacks=callbacks,
            sample_weight=key,
        )
        return FittedJointNeural(self.recipe, schema, training, model)


@dataclasses.dataclass(frozen=True)
class FittedJointNeural(windows.RollMixin, ForecasterBase):
    """A fixed multivariate predictor with a checked training prefix."""

    recipe: _Neural
    schema: datasets.Schema
    training: windows.Training
    _network: object = dataclasses.field(repr=False)

    @property
    def cutoff(self) -> pd.Timestamp:
        """Returns the last release used for fitting or model selection."""
        return self.schema.cutoff

    def prepare_network(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> tuple[Any, Any]:
        """Checks chronology and training values before any predictions."""
        history = datasets.runner_history(history, self.schema)
        self.schema.check(history, future, freq)
        grid = datasets.inputs(history, future, freq, self.recipe, self.schema)
        return grid, self._network

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        grid, model = self.prepare_network(history, future, freq=freq)
        return _backend().predict(self.recipe, model, grid)

    def predict(
        self,
        history: DataSource,
        *,
        horizon: int,
        future: DataSource | None = None,
    ) -> pd.DataFrame:
        """Forecasts after history, including any required publication gap."""
        past, grid, origin = datasets.request(
            self.schema, history, horizon, future
        )
        rows = self(past, grid, freq=self.schema.freq)
        return rows.loc[rows["ds"] >= origin].reset_index(drop=True)

    def predict_parameters(
        self,
        history: DataSource,
        *,
        horizon: int,
        future: DataSource | None = None,
    ) -> pd.DataFrame:
        """Returns conditional means, deviations and pairwise covariance.

        Each row describes unique_id and its relation to other_id on ds.
        Student models also report the lead's shared degrees of freedom.
        Beyond the first direct block, moments condition on earlier point
        predictions. Use predict_samples for propagated uncertainty.
        """
        if self.recipe.likelihood is None:
            raise ValueError("Point models have no distribution parameters")
        past, grid, origin = datasets.request(
            self.schema, history, horizon, future
        )
        prepared, model = self.prepare_network(
            past, grid, freq=self.schema.freq
        )
        rows = _backend().parameters(self.recipe, model, prepared)
        return rows.loc[rows["ds"] >= origin].reset_index(drop=True)

    def predict_samples(
        self,
        history: DataSource,
        *,
        horizon: int,
        future: DataSource | None = None,
        num_samples: int = 1000,
        quantiles: abc.Sequence[float] | None = None,
        seed: int = 0,
    ) -> pd.DataFrame:
        """Simulates joint paths or reduces them to marginal quantiles."""
        forecast = joint_neural_samples(
            self, num_samples=num_samples, quantiles=quantiles, seed=seed
        )
        past, grid, origin = datasets.request(
            self.schema, history, horizon, future
        )
        rows = forecast(past, grid, freq=self.schema.freq)
        return rows.loc[rows["ds"] >= origin].reset_index(drop=True)

    def fine_tune(
        self,
        data: DataSource,
        *,
        epochs: int = 1,
        learning_rate: float | None = None,
        new_only: bool = False,
        allow_new_targets: bool = False,
        validation_windows: int = 0,
        patience: int | None = None,
        device: str | None = None,
        min_delta: float = 0.0,
        lr_schedule: str | None = None,
        lr_period: int = 5,
        lr_factor: float = 0.5,
        min_lr: float = 0.0,
        sample_weight: str | None = None,
        validation_data: DataSource | None = None,
        validation_weight: str | None = None,
        checkpoint: str | os.PathLike[str] | None = None,
        resume: bool | str = False,
        time_limit: float | None = None,
        callbacks: neural_training.Callbacks = (),
    ) -> FittedJointNeural:
        """Updates a copy of the joint model, keeping its input vocabulary.

        Use new_only to train solely on complete output blocks whose
        component releases all follow the previous cutoff. With
        allow_new_targets, an equally sized panel can replace the old
        targets. The lexical order of string IDs determines correspondence.
        Each validation origin must follow the parent cutoff. To resume
        training, call this method again on the same parent. Explicit
        validation and cost columns follow the same rules as fit().
        """
        if {type(new_only), type(allow_new_targets)} != {bool}:
            raise ValueError("new_only and allow_new_targets must be booleans")
        recipe = update_recipe(
            self.recipe,
            epochs,
            learning_rate,
            validation_windows,
            patience,
            device,
            min_delta,
            lr_schedule,
            lr_period,
            lr_factor,
            min_lr,
        )
        fields = self.schema.fields
        grid, frame, schema, key = weights.training(
            data,
            recipe,
            fields.freq,
            fields.known,
            fields.static,
            tuple(k for k, _ in fields.vocabulary),
            fields.past,
            sample_weight,
            validation_data,
            validation_weight,
            fitted_fields=fields,
        )
        if len(schema.targets) != len(self.schema.targets):
            raise ValueError("Transfer requires the same number of targets")
        if not allow_new_targets and schema.targets != self.schema.targets:
            raise ValueError("Target IDs must match or set allow_new_targets")
        if recipe.validation_windows:
            splits = windows.splits(
                frame,
                recipe.validation_windows,
                recipe.block_size,
                bool(fields.known),
            )
            dates = frame["ds"].drop_duplicates().sort_values()
            if self.cutoff >= dates.iloc[splits[0][1]]:
                raise ValueError(
                    "Validation origins must follow the prior cutoff"
                )
        state = [schema.signature, self.cutoff.isoformat(), new_only]
        network, training = _backend().train(
            recipe,
            grid,
            frame,
            freq=json.dumps([*state, self.schema.targets]),
            initial=self._network,
            after=self.cutoff if new_only else None,
            checkpoint=checkpoint,
            resume=resume,
            time_limit=time_limit,
            callbacks=callbacks,
            sample_weight=key,
        )
        schema = dataclasses.replace(
            schema, cutoff=max(self.cutoff, schema.cutoff)
        )
        return FittedJointNeural(recipe, schema, training, network)

    @objects.writes
    def save(
        self, path: str | os.PathLike[str], *, data_only: bool = False
    ) -> None:
        """Writes numeric CPU weights and JSON metadata as an atomic NPZ."""
        with objects.fallback(self, path, data_only):
            _archive().save(self, self._network, path)


def joint_neural(
    architecture: str = "gru",
    *,
    likelihood: str | None = "gaussian",
    **settings: Any,
) -> _Joint:
    """Builds a joint model for two or more aligned series.

    Args:
        architecture: One of gru, lstm, rnn, mlp, tcn, dlinear or nlinear.
        likelihood: Use gaussian or student_t for learned cross-target
            covariance, dirichlet for shares that sum to one on every date or
            None to train with a point loss.
        **settings: Training and window options accepted by neural(), e.g.
            context, block_size, epochs, patience, validation_windows and seed.

    Returns:
        A callable for run() or a recipe with a fit() method. Each unique_id
        becomes one input and output component in the same fixed vector.
    """
    if not isinstance(architecture, str) or architecture not in {
        "gru",
        "lstm",
        "rnn",
        "mlp",
        "tcn",
        "dlinear",
        "nlinear",
    }:
        raise ValueError(
            "Expected gru, lstm, rnn, mlp, tcn, dlinear or nlinear"
        )
    if likelihood is not None and (
        not isinstance(likelihood, str) or likelihood not in _LIKELIHOODS
    ):
        raise ValueError(
            f"Joint likelihood must be None or in {sorted(_LIKELIHOODS)}"
        )
    # The Dirichlet law has no counterpart for a single target.
    marginal = None if likelihood == "dirichlet" else likelihood
    recipe = dataclasses.replace(
        neural(architecture, likelihood=marginal, **settings),
        likelihood=likelihood,
    )
    if recipe.output_chunk_shift:
        raise ValueError("joint_neural does not support output_chunk_shift")
    if recipe.devices != 1:
        raise ValueError("joint_neural trains on one device. Omit devices.")
    if recipe.mixed_precision:
        raise ValueError("joint_neural trains in 32 bits only")
    return _Joint(recipe)


def joint_neural_samples(
    model: _Joint | FittedJointNeural,
    *,
    num_samples: int = 1000,
    quantiles: abc.Sequence[float] | None = None,
    seed: int = 0,
) -> Forecaster:
    """Wraps a recipe or frozen model for probabilistic evaluation."""
    if not isinstance(model, (_Joint, FittedJointNeural)) or (
        model.recipe.likelihood not in _LIKELIHOODS
    ):
        raise ValueError("Sampling requires a joint neural likelihood")
    sampler = sampling.Sampler.create(num_samples, quantiles, seed, 0)

    def forecast(history, future, *, freq):
        return sampler.run(
            _backend(), model, model.recipe, history, future, freq
        )

    return forecast


@objects.reads
def load_joint_neural(
    path: str | os.PathLike[str],
    *,
    trusted: bool = False,
    sha256: str | None = None,
) -> FittedJointNeural:
    """Restores a predictor on CPU from FittedJointNeural.save."""
    if objects.stored(path):
        return objects.restored(path, FittedJointNeural, trusted)
    return FittedJointNeural(*_archive().load(path, joint_neural))
