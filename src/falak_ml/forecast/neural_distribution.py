# SPDX-License-Identifier: SUL-1.0
"""Compares native neural trajectories with marginal rank calibration."""

from __future__ import annotations

from collections import abc
import dataclasses

import pandas as pd

from falak_ml.forecast import _neural_sampling
from falak_ml.forecast import _neural_shifted
from falak_ml.forecast import _neural_windows
from falak_ml.forecast.anomalies import _Cutoff
from falak_ml.forecast import historical_errors
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.neural import FittedNeural
from falak_ml.forecast.neural import sampling_model
from falak_ml.forecast.probabilistic import probabilistic


@dataclasses.dataclass(frozen=True)
class NeuralDistribution:
    """Paired paths and the held-out observations used for calibration.

    Attributes:
        raw: Native samples, with actuals only for historical issues.
        calibrated: Rank-adjusted copies of those paths, or None if disabled.
        calibration: One row per outer origin, calibration origin, series and
            selected lead. Empty if calibration is disabled.
    """

    raw: pd.DataFrame
    calibrated: pd.DataFrame | None
    calibration: pd.DataFrame

    def residuals(
        self, *, as_of: _Cutoff | None = None, last_points_only: bool = False
    ) -> historical_errors.ResidualReport:
        """Compares historical medians using only outcomes released by as_of."""
        if "actual" not in self.raw:
            raise ValueError("Historical residuals require windows")
        return historical_errors.residuals(
            self.samples, as_of=as_of, last_points_only=last_points_only
        )

    @property
    def samples(self) -> pd.DataFrame:
        """Returns a combined table ready for distribution_scores."""
        if self.calibrated is None:
            return self.raw.copy()
        return pd.concat([self.raw, self.calibrated], ignore_index=True)


def neural_distribution(
    data: DataSource,
    model: _neural_windows.Recipe | FittedNeural | str = "deepar",
    *,
    horizon: int | abc.Sequence[int],
    windows: int | None = None,
    step: int | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    max_history: int | None = None,
    num_samples: int = 1000,
    seed: int = 0,
    calibration_windows: int = 0,
    calibration_stride: int | None = None,
) -> NeuralDistribution:
    """Simulates raw and optionally calibrated paths with the same weights.

    Args:
        data: Regular panel accepted by probabilistic.
        model: Likelihood or dropout recipe, architecture name or frozen fit.
        horizon: Number of steps or increasing leads after any configured
            output_chunk_shift. Reported leads include that shift.
        windows: Historical issues to evaluate. Omit for a live forecast.
        step: Spacing of historical issues. Defaults to the maximum requested
            lead before adding the shift.
        freq: Pandas calendar frequency.
        known: Future numeric inputs with known_at timestamps.
        past: Inputs observed with the target.
        static: Constant numeric features per series.
        categorical: Constant categorical features per series.
        max_history: Optional limit on published periods per outer origin.
        num_samples: Number of simulated trajectories per series.
        seed: Local sampling seed, independent of the training seed.
        calibration_windows: Number of retrospective issues reserved per
            outer origin. Zero returns raw paths only.
        calibration_stride: Steps between retrospective issues. Defaults to
            the maximum requested lead before adding the shift. Smaller
            strides use overlapping targets.

    Returns:
        Paired samples and calibration evidence. For each outer issue, a
        recipe trains once on labels released before the earliest calibration
        origin. A supplied frozen model must already predate that origin.
        Both distributions share weights, history and simulated innovations.
    """
    model, recipe = sampling_model(model)
    sampler = _neural_sampling.Sampler.create(
        num_samples, None, seed, calibration_windows, calibration_stride
    )
    if recipe.output_chunk_shift:
        return NeuralDistribution(
            *_neural_shifted.simulate(
                data,
                model,
                recipe,
                sampler,
                horizon=horizon,
                windows=windows,
                step=step,
                freq=freq,
                known=known,
                past=past,
                static=static,
                categorical=categorical,
                max_history=max_history,
            )
        )
    evidence = []

    def paired(history, future, *, freq):
        return sampler.run(
            _neural_windows.backend(),
            model,
            recipe,
            history,
            future,
            freq,
            evidence=evidence,
        )

    rows = probabilistic(
        data,
        {"raw": paired},
        horizon=horizon,
        windows=windows,
        step=step,
        freq=freq,
        known=known,
        past=past,
        static=static,
        categorical=categorical,
        max_history=max_history,
    )
    if not calibration_windows:
        return NeuralDistribution(rows, None, pd.DataFrame())
    adjusted = rows["sample"] >= sampler.count
    raw = rows.loc[~adjusted].reset_index(drop=True)
    calibrated = rows.loc[adjusted].reset_index(drop=True)
    calibrated["model"] = "calibrated"
    calibrated["sample"] -= sampler.count
    audit = pd.concat(evidence, ignore_index=True)
    audit = audit[audit["horizon"].isin(raw["horizon"].unique())]
    return NeuralDistribution(raw, calibrated, audit.reset_index(drop=True))
