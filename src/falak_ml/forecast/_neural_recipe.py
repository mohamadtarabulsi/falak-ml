# SPDX-License-Identifier: SUL-1.0
"""Fits frozen neural networks from history or prepared windows."""

from __future__ import annotations

from collections import abc
import os

from falak_ml.forecast import _neural_best
from falak_ml.forecast import _neural_panel as pooled
from falak_ml.forecast import _neural_windows as windows
from falak_ml.forecast import neural_training
from falak_ml.forecast._neural_fitted import FittedNeural
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.neural_dataset import NeuralTrainingDataset


class Trainable(windows.Recipe):
    """Shares the same optimization and schema checks across architectures."""

    @neural_training.collective
    def fit(
        self,
        data: DataSource,
        *,
        freq: str = "D",
        known: abc.Sequence[str] = (),
        past: abc.Sequence[str] = (),
        static: abc.Sequence[str] = (),
        categorical: abc.Sequence[str] = (),
        sample_weight: str | None = None,
        validation_data: DataSource | None = None,
        validation_weight: str | None = None,
        checkpoint: str | os.PathLike[str] | None = None,
        best_checkpoint: str | os.PathLike[str] | None = None,
        resume: bool | str = False,
        time_limit: float | None = None,
        callbacks: neural_training.Callbacks = (),
        training_options: neural_training.TrainingOptions | None = None,
    ) -> FittedNeural:
        """Trains once using data released before the next forecast origin.

        A training window can read a plan that was published after the
        window's first target date. Use training_dataset() and
        fit_from_dataset() to leave such windows out.

        Args:
            data: Historical panel or data path accepted by forecast.prepare.
            freq: Pandas frequency shared by all series.
            known: Optional numeric covariate names. Supply known_at with them.
            past: Numeric features released alongside each target.
            static: Numeric constants per ID, repeated on history rows.
            categorical: Text or integer constants encoded per fitted level.
            sample_weight: Nonnegative target weight column, released with y.
                Also weights validation MAE for an internal split.
            validation_data: Separate panel of validation_windows blocks plus
                any leading shift, immediately following the training panel.
            validation_weight: Independent target weight column in
                validation_data. Defaults to uniform validation weights.
            checkpoint: Write recoverable training state here each epoch.
            best_checkpoint: Path for the lowest-MAE inference archive. It
                must be new, unless resume continues the fit that wrote it.
            resume: Continue from checkpoint up to the total epoch budget.
                "auto" starts a new fit if that file doesn't exist yet.
            time_limit: Seconds after which training stops. The unfinished
                epoch is dropped and the best complete epoch is returned. The
                first epoch always finishes.
            callbacks: Epoch observers. Return False to stop after saving.
            training_options: Custom training components for this fit only.

        Returns:
            A model with fixed weights for later forecast origins.
        """
        if (
            self.output_chunk_shift
            or validation_data is not None
            or validation_weight is not None
        ):
            dataset = self.training_dataset(
                data,
                freq=freq,
                known=known,
                past=past,
                static=static,
                categorical=categorical,
                sample_weight=sample_weight,
                validation_data=validation_data,
                validation_weight=validation_weight,
            )
            return self.fit_from_dataset(
                dataset,
                checkpoint=checkpoint,
                best_checkpoint=best_checkpoint,
                resume=resume,
                time_limit=time_limit,
                callbacks=callbacks,
                training_options=training_options,
            )
        grid, frame, signature, schema, cutoff = pooled.training(
            data, freq, known, static, categorical, past, self, sample_weight
        )
        network, training = windows.backend().train(
            self,
            grid,
            frame,
            signature,
            best=_neural_best.bind(self, schema, cutoff, best_checkpoint),
            checkpoint=checkpoint,
            resume=resume,
            time_limit=time_limit,
            callbacks=callbacks,
            training_options=training_options,
        )
        return FittedNeural(
            self, freq, schema.known, cutoff, network, training, schema
        )

    def training_dataset(
        self,
        data: DataSource,
        *,
        freq: str = "D",
        known: abc.Sequence[str] = (),
        past: abc.Sequence[str] = (),
        static: abc.Sequence[str] = (),
        categorical: abc.Sequence[str] = (),
        sample_weight: str | None = None,
        validation_data: DataSource | None = None,
        validation_weight: str | None = None,
    ) -> NeuralTrainingDataset:
        """Prepares windows with inputs released before each issue date.

        Data and feature arguments follow fit(). Windows with any unreleased
        context or known features at their issue date are excluded.
        """
        return NeuralTrainingDataset.prepare(
            self,
            data,
            freq,
            known,
            past,
            static,
            categorical,
            sample_weight,
            validation_data=validation_data,
            validation_weight=validation_weight,
        )

    @neural_training.collective
    def fit_from_dataset(
        self,
        dataset: NeuralTrainingDataset,
        *,
        checkpoint: str | os.PathLike[str] | None = None,
        best_checkpoint: str | os.PathLike[str] | None = None,
        resume: bool | str = False,
        time_limit: float | None = None,
        callbacks: neural_training.Callbacks = (),
        training_options: neural_training.TrainingOptions | None = None,
    ) -> FittedNeural:
        """Fits selected windows using the dataset's fixed validation split."""
        if not isinstance(dataset, NeuralTrainingDataset):
            raise TypeError("Use training_dataset() to prepare windows")
        schema, cutoff, network, training = dataset.fit(
            self,
            checkpoint=checkpoint,
            best_checkpoint=best_checkpoint,
            resume=resume,
            time_limit=time_limit,
            callbacks=callbacks,
            training_options=training_options,
        )
        return FittedNeural(
            self, schema.freq, schema.known, cutoff, network, training, schema
        )
