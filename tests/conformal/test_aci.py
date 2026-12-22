# SPDX-License-Identifier: SUL-1.0
"""Adaptive coverage, clipping, state restoration and feedback tests."""

import dataclasses
import decimal

import pytest

from falak_ml.conformal import grid_aci
from falak_ml.conformal import online_aci
from falak_ml.conformal import quantile_levels

_LEVELS = quantile_levels.QUANTILE_LEVELS


def test_integral_feedback() -> None:
    """A miss lowers miscoverage while repeated hits raise it."""
    control = online_aci.OnlineACI()
    assert control.update(0) == decimal.Decimal(".0955")
    assert control.update(1) == decimal.Decimal(".096")
    assert control.update(0.9) == decimal.Decimal(".096")
    for _ in range(100):
        control.update(0)
    assert control.aci_alpha == control.alpha_lower
    for _ in range(1200):
        control.update(1)
    assert control.aci_alpha == control.alpha_upper
    control.reset()
    assert control.aci_alpha == decimal.Decimal(".1")
    assert control.n_updates == 0


def test_pid_window_and_restore() -> None:
    """Restoring a PID controller preserves the integral and derivative."""
    control = online_aci.OnlineACI.pid(integral_window=2)
    assert control.update(0) == decimal.Decimal(".0406")
    assert control.update(1) == decimal.Decimal(".1512")
    state = control.snapshot()
    restored = online_aci.OnlineACI.pid(integral_window=2)
    restored.restore_state(state)
    assert restored.update(1) == control.update(1) == decimal.Decimal(".1072")
    assert control.snapshot() == restored.snapshot()
    with pytest.raises(ValueError):
        restored.restore_state(dataclasses.replace(state, errors=()))
    assert control.snapshot() == restored.snapshot()


@pytest.mark.parametrize("invalid", ("NaN", "inf", "invalid", -1, 1.1))
def test_bad_feedback(invalid: online_aci.Number) -> None:
    """Malformed feedback leaves the controller untouched.

    Args:
        invalid: Input outside the accepted feedback domain.
    """
    control = online_aci.OnlineACI()
    with pytest.raises(ValueError):
        control.update(invalid)
    assert control.n_updates == 0


def test_invalid_configuration() -> None:
    """The integral gain and window must be positive, with valid coverage."""
    with pytest.raises(ValueError):
        online_aci.OnlineACI(gamma=decimal.Decimal(0))
    with pytest.raises(ValueError):
        online_aci.OnlineACI.pid(target_coverage=1)
    with pytest.raises(ValueError):
        online_aci.OnlineACI.pid(integral_window=0)


def test_tail_direction_and_grid_interpolation() -> None:
    """Lower and upper tail violations move their levels outward."""
    lower, upper = _LEVELS[0], _LEVELS[-1]
    nominal = {value: 2 * value for value in _LEVELS}
    control = grid_aci.QuantileGridACI()
    assert control.adjust_grid(nominal) == nominal
    assert control.update_from_outcome(-1, nominal) == 7
    adjusted = control.adjust_grid(nominal)
    assert adjusted[lower] < nominal[lower]
    assert adjusted[upper] < nominal[upper]
    assert adjusted[lower] == 2 * control.effective_levels()[lower]
    assert control.n_outcomes == 1
    control.reset()
    control.update_from_outcome(3, nominal)
    assert control.adjust_grid(nominal)[upper] > nominal[upper]


def test_partial_updates_and_atomic_restore() -> None:
    """A missing level keeps its own feedback state during partial updates."""
    control = grid_aci.QuantileGridACI()
    assert control.update_from_outcome(2, {}) == 0
    assert control.update_from_outcome(1, {_LEVELS[0]: _LEVELS[0]}) == 1
    saved = control.snapshot()
    assert saved[_LEVELS[0]].n_updates == 1
    assert saved[_LEVELS[1]].n_updates == 0
    control.reset()
    control.restore_state(saved, n_outcomes=1)
    assert control.snapshot() == saved
    with pytest.raises(ValueError):
        control.restore_state(saved, n_outcomes=0)
    with pytest.raises(ValueError):
        control.update_from_outcome(
            1, {_LEVELS[0]: _LEVELS[0], _LEVELS[1]: decimal.Decimal("NaN")}
        )
    assert control.snapshot() == saved


def test_crossing_repair() -> None:
    """Rearrangement preserves an ordered grid with conflicting feedback."""
    control = grid_aci.QuantileGridACI(gamma=decimal.Decimal(1))
    nominal = dict(zip(_LEVELS, _LEVELS, strict=True))
    for _ in range(10):
        control.update_from_outcome(1, {_LEVELS[0]: _LEVELS[0]})
    estimates = list(control.adjust_grid(nominal).values())
    assert estimates == sorted(estimates)
    with pytest.raises(ValueError):
        control.adjust_grid({})
    with pytest.raises(ValueError):
        control.adjust_grid({**nominal, _LEVELS[0]: decimal.Decimal(1)})
