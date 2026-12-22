# SPDX-License-Identifier: SUL-1.0
"""Keeps the models of a preset when a series is short, or says why not."""

import dataclasses
import warnings

import pandas as pd

from falak_ml.forecast import _callers
from falak_ml.forecast import _origins
from falak_ml.forecast import _predictor_plan as plan
from falak_ml.forecast import _predictor_presets as presets
from falak_ml.forecast import _validation


@dataclasses.dataclass(frozen=True)
class _Trial:
    """Builds the lineup of a preset for different numbers of windows."""

    config: object
    history: pd.DataFrame
    step: int | None
    cutoffs: object
    calibration: int
    preset: str | None
    exclude: object

    def models(self, windows: int | None) -> dict:
        """Returns the models for some windows, or nothing if none fit."""
        try:
            _, models = plan.prepare(
                self.config,
                self.history,
                None,
                windows,
                self.step,
                self.cutoffs,
                self.preset,
                self.calibration,
                self.exclude,
            )
        except ValueError:
            return {}
        return models

    def left_out(self, models: dict) -> list[str]:
        """Lists the models of the preset that need more rows."""
        kept = [*models, *self.exclude]
        return presets.absent(self.config, self.preset, kept)

    def fewer(self, models: dict, count: int) -> tuple[int, dict] | None:
        """Finds fewer windows that allow the most models."""
        best, windows = {}, None
        for size in range(count - 1, 0, -1) if self.cutoffs is None else ():
            found = self.models(size)
            if len(found) > len(best):
                best, windows = found, size
            elif best and not self.left_out(best):
                break
        # Windows that do not fit at all are only replaced by complete ones.
        allowed = len(self.left_out(models)) if models else 1
        if best and len(self.left_out(best)) < allowed:
            return windows, best
        return None

    def needed(self, count: int, rows: int) -> int | None:
        """Adds rows before the first window, if its date is fixed."""
        following = self.history.groupby("unique_id")["ds"].shift(-1)
        late = (self.history["available_at"] >= following).any()
        if self.cutoffs is not None or late:
            return None
        horizon = self.config.horizon
        spacing = (
            horizon
            if self.step is None
            else _validation.positive(self.step, "step")
        )
        reserved = horizon * (1 + int(self.calibration))
        return reserved + (count - 1) * spacing + rows


def _warn(sizes: pd.Series, reason: str, names, windows, needed) -> None:
    """Names the shortest series and what to do about it."""
    if names:
        reason += ". Left out: " + ", ".join(names)
    advice = [f"windows={windows}"] if windows else []
    if sizes.max() >= (needed or sizes.min() + 1):
        least = needed or "..."
        advice.append(
            f"Predictor(min_history={least}) to keep short series out of "
            "validation and still forecast them"
        )
    if advice:
        reason += ". Use " + ", or ".join(advice)
    warnings.warn(
        f"{sizes.idxmin()} has {sizes.min()} rows, too few {reason}",
        stacklevel=_callers.depth(),
    )


def settle(
    config, history, windows, step, cutoffs, calibration, requirements
) -> int | None:
    """Takes fewer than the usual three windows if that keeps more models.

    A warning names the shortest series and any models that are left out.

    Args:
        config: Settings of the predictor.
        history: Normalized rows of every series.
        windows: Requested number of validation windows, or None.
        step: Distance between them, by default the horizon.
        cutoffs: Explicit forecast dates that replace the windows.
        calibration: Windows reserved after the validation windows.
        requirements: The preset and the models to exclude from it.

    Returns:
        The windows to use, with None for the usual number.
    """
    plan.validate_windows(calibration)
    count = _origins.windows(windows, step, cutoffs)
    trial = _Trial(
        config,
        history,
        step,
        cutoffs,
        calibration,
        requirements.preset,
        requirements.exclude,
    )
    sizes = history.groupby("unique_id").size()
    ample = trial.needed(count, config.horizon + 4)
    if ample and sizes.min() >= ample:
        return windows
    models = trial.models(windows)
    if models and not trial.left_out(models):
        return windows
    fewer = trial.fewer(models, count)
    usual = windows is None and not requirements.preview
    switch = usual and fewer is not None
    if not models and not switch:
        # The checks before training explain what is wrong.
        return windows
    needed = trial.needed(count, presets.enough(config, requirements.preset))
    reason = "to validate every model"
    advised = fewer and fewer[0]
    if switch:
        windows, models = fewer
        advised = None
        reason += f" on 3 windows, so windows={windows} is used"
    _warn(sizes, reason, trial.left_out(models), advised, needed)
    return windows
