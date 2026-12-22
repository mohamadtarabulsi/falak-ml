# SPDX-License-Identifier: SUL-1.0
"""Continues neural training on revised or extended panels."""

from __future__ import annotations

import dataclasses
import json
import os
from typing import TYPE_CHECKING

from falak_ml.forecast import _neural_best
from falak_ml.forecast import _neural_freeze
from falak_ml.forecast import _neural_panel as pooled
from falak_ml.forecast import _neural_windows as windows
from falak_ml.forecast import _validation
from falak_ml.forecast import neural_training
from falak_ml.forecast.data import DataSource

if TYPE_CHECKING:
    from falak_ml.forecast.neural import FittedNeural


def _recipe(
    previous,
    epochs,
    learning_rate,
    validation,
    patience,
    device,
    min_delta,
    lr_schedule,
    lr_period,
    lr_factor,
    min_lr,
):
    """Preserves the input layout, head and optimizer configuration."""
    rate = previous.learning_rate if learning_rate is None else learning_rate
    windows.check_recipe(
        previous.architecture, previous.calendar, previous.seed, rate
    )
    device, validation, patience, delta = windows.settings(
        previous.device if device is None else device,
        validation,
        patience,
        min_delta,
        lr_schedule,
    )
    policy, period, factor, floor = neural_training.schedule(
        rate, validation, lr_schedule, lr_period, lr_factor, min_lr
    )
    return dataclasses.replace(
        previous,
        lr_schedule=policy,
        lr_period=period,
        lr_factor=factor,
        min_lr=floor,
        epochs=_validation.positive(epochs, "epochs"),
        learning_rate=float(rate),
        validation_windows=validation,
        patience=patience,
        min_delta=delta,
        device=device,
    )


class FineTuningMixin:
    """Continues training without mutating a fitted neural model."""

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Returns the exact names available for selective fine-tuning."""
        return tuple(name for name, _ in self._network.named_parameters())

    @neural_training.collective
    def fine_tune(
        self,
        data: DataSource,
        *,
        epochs: int = 1,
        learning_rate: float | None = None,
        new_only: bool = False,
        parameters: _neural_freeze.Selection | None = None,
        sample_weight: str | None = None,
        validation_windows: int = 0,
        patience: int | None = None,
        device: str | None = None,
        min_delta: float = 0.0,
        lr_schedule: str | None = None,
        lr_period: int = 5,
        lr_factor: float = 0.5,
        min_lr: float = 0.0,
        checkpoint: str | os.PathLike[str] | None = None,
        best_checkpoint: str | os.PathLike[str] | None = None,
        resume: bool | str = False,
        time_limit: float | None = None,
        callbacks: neural_training.Callbacks = (),
        training_options: neural_training.TrainingOptions | None = None,
    ) -> FittedNeural:
        """Fits an independent copy of this network with a fresh optimizer.

        Args:
            data: Training histories including all required context rows and
                original features. IDs may differ. Categories must be familiar.
            epochs: Maximum additional epochs for this update.
            learning_rate: Overrides the original optimizer learning rate.
            new_only: Restrict target losses to releases strictly after the
                previous global cutoff. Older observations still supply context.
            parameters: Use {"freeze": ["encoder.*"]} to exclude layers or
                {"unfreeze": ["head.*"]} to update only the matches. Check
                parameter_names for this model's case-sensitive names.
            sample_weight: Weight column multiplied by the release mask.
            validation_windows: Final blocks to reserve for validation. Their
                origins must follow the previous cutoff.
            patience: Optional early stopping patience on validation MAE.
            device: Training device. Defaults to the previous recipe setting.
            min_delta: Minimum validation gain to reset the patience counter.
            lr_schedule: Optional step, cosine or plateau for this update.
            lr_period: Epochs per drop or length of cosine decay.
            lr_factor: Multiplier for step and plateau.
            min_lr: Learning rate floor.
            checkpoint: Save the latest complete update epoch to this path.
            best_checkpoint: Path for the lowest-MAE inference archive. It
                must be new, unless resume continues the fit that wrote it.
            resume: Resume the same update from the original parent model, or
                "auto" to start it if the checkpoint doesn't exist yet.
            time_limit: Seconds after which training stops. The unfinished
                epoch is dropped and the best complete epoch is returned. The
                first epoch always finishes.
            callbacks: Epoch observers. Return False to stop after saving.
            training_options: Custom training components for this fit only.

        Returns:
            A new forecaster retaining the feature schema, with training
            diagnostics for this update and a nondecreasing release cutoff.
        """
        if not isinstance(new_only, bool):
            raise ValueError("new_only must be a boolean")
        trainable = _neural_freeze.resolve(self.parameter_names, parameters)
        recipe = _recipe(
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
        fields = self.fields
        grid, frame, signature, _, cutoff = pooled.training(
            data,
            fields.freq,
            fields.known,
            fields.static,
            tuple(name for name, _ in fields.vocabulary),
            fields.past,
            recipe,
            sample_weight,
            fitted_fields=fields,
            after=self.cutoff if new_only else None,
        )
        if new_only and frame["available_at"].max() <= self.cutoff:
            raise ValueError("new_only needs targets released after the cutoff")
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
        signature = json.dumps(
            [signature, self.cutoff.isoformat(), new_only, sample_weight]
        )
        if trainable is not None:
            signature = json.dumps([signature, trainable])
        network, training = windows.backend().train(
            recipe,
            grid,
            frame,
            signature,
            initial=self._network,
            trainable=trainable,
            best=_neural_best.bind(
                recipe, fields, max(cutoff, self.cutoff), best_checkpoint
            ),
            checkpoint=checkpoint,
            resume=resume,
            time_limit=time_limit,
            callbacks=callbacks,
            training_options=training_options,
        )
        return dataclasses.replace(
            self,
            recipe=recipe,
            cutoff=max(cutoff, self.cutoff),
            _network=network,
            training=training,
        )
