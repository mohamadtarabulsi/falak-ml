# SPDX-License-Identifier: SUL-1.0
"""Checks custom PyTorch training components against built-in baselines."""

import functools
import math

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


@pytest.fixture(name="torch")
def _torch():
    return pytest.importorskip("torch")


@pytest.fixture(name="panel")
def _panel():
    pytest.importorskip("torch")
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 24),
            "ds": np.tile(pd.date_range("2024", periods=24), 2),
            "y": np.sin(np.arange(48)),
            "importance": np.arange(48),
        }
    )


def _recipe(**options):
    return forecast.neural(
        "gru",
        context=4,
        hidden_size=4,
        batch_size=8,
        block_size=2,
        epochs=4,
        learning_rate=0.01,
        **options,
    )


def test_step_schedule_and_inference(panel, torch, tmp_path):
    """Custom SGD changes learned forecasts, with portable inference weights."""
    optimizer = functools.partial(torch.optim.SGD, momentum=0.7)
    scheduler = functools.partial(
        torch.optim.lr_scheduler.StepLR, step_size=1, gamma=0.5
    )
    options = forecast.TrainingOptions(optimizer=optimizer, scheduler=scheduler)
    recipe = _recipe(validation_windows=2)
    history = panel.ds.dt.day <= 20
    events = []
    path = tmp_path / "best.npz"
    model = recipe.fit(
        panel[history],
        validation_data=panel[~history],
        best_checkpoint=path,
        callbacks=[events.append],
        training_options=options,
    )
    rates = [0.01, 0.005, 0.0025, 0.00125]
    assert model.training.learning_rates == pytest.approx(rates)
    assert [event.learning_rate for event in events] == pytest.approx(rates)
    assert (
        model.training.train_loss[0] != recipe.fit(panel).training.train_loss[0]
    )
    expected = model.predict(panel, horizon=2)
    restored = forecast.load_neural(path)
    pd.testing.assert_frame_equal(expected, restored.predict(panel, horizon=2))
    using_dataset = recipe.fit_from_dataset(
        recipe.training_dataset(panel), training_options=options
    )
    pd.testing.assert_frame_equal(
        expected, using_dataset.predict(panel, horizon=2)
    )


def test_weighted_point_loss(panel, torch):
    """Unreduced L1 gives identical fits to the built-in weighted MAE."""
    options = forecast.TrainingOptions(loss=torch.nn.L1Loss(reduction="none"))
    actual = _recipe().fit(
        panel, sample_weight="importance", training_options=options
    )
    expected = _recipe(loss="mae").fit(panel, sample_weight="importance")
    assert actual.training == expected.training
    pd.testing.assert_frame_equal(
        expected.predict(panel, horizon=3), actual.predict(panel, horizon=3)
    )


def test_custom_fine_tuning(panel, torch):
    """A fresh optimizer can be applied to previously learned weights."""
    parent = _recipe().fit(panel[panel.ds.dt.day <= 14])
    before = parent.predict(panel, horizon=2)
    options = forecast.TrainingOptions(
        optimizer=torch.optim.RMSprop,
        loss=lambda predicted, true: (predicted - true).abs(),
    )
    tuned = parent.fine_tune(
        panel, epochs=2, new_only=True, training_options=options
    )
    pd.testing.assert_frame_equal(parent.predict(panel, horizon=2), before)
    assert not before.equals(tuned.predict(panel, horizon=2))
    assert tuned.training.epochs_run == 2


def test_plateau(panel, torch):
    """Validation MAE goes to the scheduler between training epochs."""
    recorded = []

    class Plateau(torch.optim.lr_scheduler.ReduceLROnPlateau):
        """Records the scheduler's score before taking its usual step."""

        def step(self, metrics, epoch=None):
            recorded.append(metrics)
            super().step(metrics, epoch)

    options = forecast.TrainingOptions(
        scheduler=functools.partial(
            Plateau, patience=0, threshold=1e6, threshold_mode="abs", factor=0.5
        )
    )
    recipe = _recipe(validation_windows=1, likelihood="gaussian")
    result = recipe.fit(panel, training_options=options)
    assert recorded == list(result.training.validation_mae[:-1])
    assert result.training.learning_rates == pytest.approx(
        (0.01, 0.01, 0.005, 0.0025)
    )
    with pytest.raises(ValueError, match="validation"):
        _recipe().fit(panel, training_options=options)


def _fit_recording_rates(recipe, panel, torch, **options):
    """Returns the model and the rate that each optimizer update used."""
    rates, reported = [], []

    class Recorder(torch.optim.SGD):
        """Notes the rate that each update uses."""

        def step(self, closure=None):
            rates.append(self.param_groups[0]["lr"])
            return super().step(closure)

    model = recipe.fit(
        panel,
        callbacks=[lambda event: reported.extend(event.learning_rates)],
        training_options=forecast.TrainingOptions(
            optimizer=Recorder, **options
        ),
    )
    assert reported == rates
    return model, rates


def test_scheduler_steps_after_every_update(panel, torch):
    """One cycle over the whole fit, counted by hand from the window number."""
    recipe = _recipe(accumulate_grad_batches=2)
    windows = len(recipe.training_dataset(panel))
    assert windows == 2 * (24 - 6 + 1)
    updates = recipe.epochs * math.ceil(windows / 16)
    cycle = functools.partial(
        torch.optim.lr_scheduler.OneCycleLR, max_lr=0.05, total_steps=updates
    )
    model, rates = _fit_recording_rates(
        recipe, panel, torch, scheduler=cycle, scheduler_interval="step"
    )
    solver = torch.optim.SGD([torch.zeros(1)], lr=0.01)
    scheduler = cycle(solver)
    expected = []
    for _ in range(updates):
        expected.append(solver.param_groups[0]["lr"])
        solver.step()
        scheduler.step()
    assert rates == expected
    assert model.training.learning_rates == tuple(rates[::3])


def test_step_and_epoch_schedules_agree(panel, torch):
    """Halving at the last update of an epoch equals halving in between."""
    recipe = _recipe()
    size = math.ceil(len(recipe.training_dataset(panel)) / recipe.batch_size)
    schedule = torch.optim.lr_scheduler.LambdaLR
    by_epoch, first = _fit_recording_rates(
        recipe,
        panel,
        torch,
        scheduler=functools.partial(schedule, lr_lambda=lambda n: 0.5**n),
    )
    by_step, second = _fit_recording_rates(
        recipe,
        panel,
        torch,
        scheduler=functools.partial(
            schedule, lr_lambda=lambda n: 0.5 ** (n // size)
        ),
        scheduler_interval="step",
    )
    assert first == second
    assert first[size - 1 : size + 1] == [0.01, 0.005]
    assert by_epoch.training == by_step.training
    pd.testing.assert_frame_equal(
        by_epoch.predict(panel, horizon=2), by_step.predict(panel, horizon=2)
    )


def test_invalid_scheduler_interval(panel, torch):
    for value in ("batch", None, 1):
        with pytest.raises(ValueError, match="must be 'epoch' or 'step'"):
            forecast.TrainingOptions(scheduler_interval=value)
    with pytest.raises(ValueError, match="needs a scheduler"):
        forecast.TrainingOptions(scheduler_interval="step")
    options = forecast.TrainingOptions(
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau,
        scheduler_interval="step",
    )
    with pytest.raises(ValueError, match="error of an epoch"):
        _recipe(validation_windows=1).fit(panel, training_options=options)


def test_conflicts(panel, torch, tmp_path):
    """Incompatible options fail before starting an epoch."""
    options = forecast.TrainingOptions(loss=torch.nn.L1Loss(reduction="none"))
    path = tmp_path / "recovery.npz"
    with pytest.raises(ValueError, match="recovery"):
        _recipe().fit(panel, training_options=options, checkpoint=path)
    assert not path.exists()
    with pytest.raises(ValueError, match="resume"):
        _recipe().fit(panel, training_options=options, resume=True)
    for configuration in [{"likelihood": "gaussian"}, {"loss": "mse"}]:
        with pytest.raises(ValueError, match="point model"):
            _recipe(**configuration).fit(panel, training_options=options)
    with pytest.raises(ValueError, match="optimizer"):
        _recipe(optimizer="adamw").fit(
            panel,
            training_options=forecast.TrainingOptions(
                optimizer=torch.optim.SGD
            ),
        )
    with pytest.raises(ValueError, match="lr_schedule"):
        _recipe(lr_schedule="step").fit(
            panel,
            training_options=forecast.TrainingOptions(scheduler=lambda _: None),
        )


def test_invalid_factories(panel, torch):
    """Reject unusable components including optimizers bound to other models."""
    recipe = _recipe()
    with pytest.raises(TypeError, match="training_options"):
        recipe.fit(panel, training_options={})
    with pytest.raises(TypeError, match="callable"):
        forecast.TrainingOptions(loss="mae")
    with pytest.raises(TypeError, match="Optimizer"):
        recipe.fit(
            panel,
            training_options=forecast.TrainingOptions(
                optimizer=lambda *_args, **_kwargs: None
            ),
        )
    with pytest.raises(TypeError, match="LRScheduler"):
        recipe.fit(
            panel,
            training_options=forecast.TrainingOptions(scheduler=lambda _: None),
        )
    other = torch.optim.Adam(torch.nn.Linear(2, 1).parameters())
    with pytest.raises(ValueError, match="network parameters"):
        recipe.fit(
            panel,
            training_options=forecast.TrainingOptions(
                optimizer=lambda *_args, **_kwargs: other
            ),
        )
    with pytest.raises(ValueError, match="supplied optimizer"):
        recipe.fit(
            panel,
            training_options=forecast.TrainingOptions(
                scheduler=lambda _: torch.optim.lr_scheduler.StepLR(other, 1)
            ),
        )


def test_invalid_loss(panel, torch):
    """No reduced loss, detached gradients, nonfinite or trainable criteria."""
    for loss, message in [
        (torch.nn.MSELoss(), "unreduced"),
        (lambda y, _: y.detach(), "differentiable"),
        (lambda y, _: y.detach().requires_grad_(), "disconnected"),
        (lambda y, _: y * float("nan"), "not finite before the first"),
        (torch.nn.Linear(2, 2), "trainable"),
    ]:
        with pytest.raises(ValueError, match=message):
            _recipe().fit(
                panel, training_options=forecast.TrainingOptions(loss=loss)
            )


def test_optimizer_contract(panel, torch):
    """Custom optimizer settings must match the logged training contract."""
    solver = torch.optim
    for constructor, message in [
        (lambda params, **_: solver.LBFGS(params), "closure"),
        (lambda params, **_: solver.SGD(params, lr=0.09), "learning_rate"),
    ]:
        with pytest.raises(ValueError, match=message):
            _recipe().fit(
                panel,
                training_options=forecast.TrainingOptions(
                    optimizer=constructor
                ),
            )

    def negative_rate(optimizer):
        return solver.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: -1.0)

    with pytest.raises(ValueError, match="nonnegative"):
        _recipe().fit(
            panel,
            training_options=forecast.TrainingOptions(scheduler=negative_rate),
        )
