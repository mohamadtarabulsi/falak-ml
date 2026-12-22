# SPDX-License-Identifier: SUL-1.0
"""Continues fits with a user's own PyTorch optimizer, scheduler or loss."""

import functools
import json
import re

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

torch = pytest.importorskip("torch")

_OPTIM = torch.optim
_RATES = torch.optim.lr_scheduler


def _panel():
    index = np.arange(40)
    return pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2025", periods=len(index)),
            "y": np.sin(index / 3) + index / 9,
        }
    )


def _recipe(**options):
    settings = {
        "context": 6,
        "block_size": 2,
        "hidden_size": 8,
        "epochs": 4,
        "batch_size": 8,
        "dropout": 0.2,
        "learning_rate": 0.01,
        "validation_windows": 2,
        "seed": 5,
    }
    return forecast.neural("mlp", **(settings | options))


def _warm_up(optimizer):
    """Nests two schedules, as users do for a warm-up."""
    parts = [
        _RATES.LinearLR(optimizer, start_factor=0.1, total_iters=5),
        _RATES.CosineAnnealingLR(optimizer, T_max=11),
    ]
    return _RATES.SequentialLR(optimizer, parts, milestones=[5])


def _cycle(optimizer):
    return _RATES.OneCycleLR(optimizer, max_lr=0.05, total_steps=16)


_CASES = {
    "momentum": {
        "optimizer": functools.partial(_OPTIM.SGD, momentum=0.7),
        "scheduler": functools.partial(
            _RATES.MultiStepLR, milestones=[1, 3], gamma=0.5
        ),
    },
    "one cycle": {
        "optimizer": functools.partial(_OPTIM.RMSprop, momentum=0.5),
        "scheduler": _cycle,
        "scheduler_interval": "step",
    },
    "nested": {
        "optimizer": functools.partial(_OPTIM.AdamW, amsgrad=True),
        "scheduler": _warm_up,
        "scheduler_interval": "step",
    },
    "plateau": {
        "scheduler": functools.partial(
            _RATES.ReduceLROnPlateau, patience=0, threshold=1.0
        )
    },
    "lambda": {
        "optimizer": _OPTIM.Adagrad,
        "scheduler": functools.partial(
            _RATES.LambdaLR, lr_lambda=lambda epoch: np.exp(-epoch)
        ),
    },
    "loss": {"loss": torch.nn.HuberLoss(reduction="none", delta=0.3)},
}


@pytest.mark.filterwarnings("error:Detected call")
@pytest.mark.parametrize("name", _CASES)
def test_custom_parts_continue_exactly(name, tmp_path):
    """A fit that stops twice equals one without a break in every number."""
    path = tmp_path / "last.npz"
    options = forecast.TrainingOptions(**_CASES[name])

    def fit(last, events, **checkpoint):
        return _recipe().fit(
            _panel(),
            training_options=options,
            callbacks=[events.append, lambda event: event.epoch != last],
            **checkpoint,
        )

    events, expected = [], []
    for last in (1, 3, 4):
        model = fit(last, events, checkpoint=path, resume="auto")
    control = fit(4, expected)
    assert events == expected
    assert model.training == control.training
    pd.testing.assert_frame_equal(
        model.predict(_panel(), horizon=3),
        control.predict(_panel(), horizon=3),
        check_exact=True,
    )
    with np.load(path, allow_pickle=False) as arrays:
        assert all(arrays[key].dtype != object for key in arrays.files)


_SGD = functools.partial(_OPTIM.SGD, momentum=0.7)
_STEP = functools.partial(_RATES.StepLR, step_size=2, gamma=0.5)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            {"optimizer": functools.partial(_OPTIM.SGD, momentum=0.9)},
            r"Changed: optimizer momentum \(0.7 before, 0.9 now\)\.",
        ),
        (
            {"optimizer": _OPTIM.RMSprop},
            r"Changed: optimizer \(SGD before, RMSprop now\)\.",
        ),
        (None, r"Changed: loss \(L1Loss before, default now\); optimizer "),
        (
            {"scheduler": functools.partial(_RATES.StepLR, step_size=3)},
            r"scheduler gamma \(0.5 before, 0.1 now\); scheduler step_size ",
        ),
        (
            {"scheduler_interval": "step"},
            r"Changed: scheduler interval \('epoch' before, 'step' now\)\.",
        ),
        (
            {"loss": torch.nn.HuberLoss(reduction="none")},
            r"Changed: loss \(L1Loss before, HuberLoss now\)\.",
        ),
    ],
)
def test_changed_parts_are_named(options, message, tmp_path):
    path = tmp_path / "last.npz"
    first = {
        "optimizer": _SGD,
        "scheduler": _STEP,
        "loss": torch.nn.L1Loss(reduction="none"),
    }
    _recipe(epochs=2).fit(
        _panel(),
        checkpoint=path,
        training_options=forecast.TrainingOptions(**first),
    )
    if options is not None:
        options = forecast.TrainingOptions(**(first | options))
    with pytest.raises(ValueError, match=message):
        _recipe().fit(
            _panel(), checkpoint=path, resume=True, training_options=options
        )


def _ramp(steps, epoch):
    return min(1.0, (epoch + 1) / steps)


@pytest.mark.parametrize(
    ("role", "values", "message"),
    [
        ("loss", (0.1, 5.0), r"Changed: loss delta \(0.1 before, 5.0 now\)\."),
        (
            "scheduler",
            (2, 20),
            r"scheduler lr_lambdas .*'2'.* before, .*'20'.* now",
        ),
    ],
)
def test_bound_settings_are_compared(role, values, message, tmp_path):
    """A partial hides its settings behind the name of a function."""

    def options(value):
        if role == "loss":
            part = functools.partial(
                torch.nn.functional.huber_loss, reduction="none", delta=value
            )
        else:
            part = functools.partial(
                _RATES.LambdaLR, lr_lambda=functools.partial(_ramp, value)
            )
        return forecast.TrainingOptions(**{role: part})

    before, now = map(options, values)
    path = tmp_path / "last.npz"
    _recipe(epochs=1).fit(_panel(), checkpoint=path, training_options=before)
    longer = _recipe(epochs=2)
    with pytest.raises(ValueError, match=message):
        longer.fit(_panel(), checkpoint=path, resume=True, training_options=now)
    longer.fit(_panel(), checkpoint=path, resume=True, training_options=before)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda old: old | {"version": 3}, "Unknown file version"),
        (
            lambda old: json.loads(
                re.sub(r"custom\.\d+", "custom.0", json.dumps(old))
            ),
            "not a complete training checkpoint .KeyError",
        ),
    ],
)
def test_file_with_other_content(change, message, tmp_path):
    """A newer format or an array named twice is refused at once."""
    options = forecast.TrainingOptions(optimizer=_SGD)
    path = tmp_path / "last.npz"
    _recipe(epochs=1).fit(_panel(), checkpoint=path, training_options=options)
    with np.load(path, allow_pickle=False) as arrays:
        state = dict(arrays)
    metadata = json.loads(state["metadata"].item())
    assert metadata["version"] == 2
    np.savez(path, **(state | {"metadata": json.dumps(change(metadata))}))
    with pytest.raises(ValueError, match=message):
        _recipe().fit(
            _panel(), checkpoint=path, resume=True, training_options=options
        )


def test_state_that_a_file_cannot_hold(tmp_path):
    """Says so after the first update, and only if there is a checkpoint."""
    updates = []

    class Remembering(torch.optim.SGD):
        """Keeps a function in its state, which would need a pickle."""

        def step(self, closure=None):
            updates.append(1)
            for param in self.param_groups[0]["params"]:
                self.state[param]["hook"] = print
            return super().step(closure)

    options = forecast.TrainingOptions(optimizer=Remembering)
    path = tmp_path / "last.npz"
    with pytest.raises(TypeError, match="optimizer Remembering: its state ho"):
        _recipe().fit(_panel(), checkpoint=path, training_options=options)
    assert len(updates) == 1
    assert not list(tmp_path.iterdir())
    _recipe(epochs=1).fit(_panel(), training_options=options)


def test_optimizer_that_forgets_is_refused(tmp_path):
    """A resumed fit never goes on with a state that differs."""

    class Forgetful(torch.optim.SGD):
        """Ignores the momentum that it saved."""

        def load_state_dict(self, state_dict):
            super().load_state_dict(state_dict | {"state": {}})

    options = forecast.TrainingOptions(
        optimizer=functools.partial(Forgetful, momentum=0.9)
    )
    path = tmp_path / "last.npz"
    _recipe(epochs=2).fit(_panel(), checkpoint=path, training_options=options)
    with pytest.raises(ValueError, match="did not restore its state"):
        _recipe().fit(
            _panel(), checkpoint=path, resume=True, training_options=options
        )
