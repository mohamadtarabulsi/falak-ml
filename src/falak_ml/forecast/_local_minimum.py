# SPDX-License-Identifier: SUL-1.0
"""History requirements shared by the catalog and automatic window planning."""

import dataclasses

from falak_ml.forecast import _count_recipes
from falak_ml.forecast import _state_space_fit


@dataclasses.dataclass(frozen=True)
class Requirement:
    """Rows for one fit, optionally followed by held-out search windows."""

    base: int
    add_leads: bool = False
    windows: int = 0
    width: int | None = None
    step: int | None = None
    check_known: bool = False

    def rows(self, horizon: int, bridge: int = 0) -> int:
        """Counts lead gaps for direct targets and scored dates for searches."""
        if self.windows:
            width = self.width or horizon
            return self.base + width + (self.windows - 1) * (self.step or width)
        if self.add_leads:
            return self.base + horizon + bridge
        return self.base

    def unavailable(self, part, horizon: int, known: bool):
        """Returns the first inner origin without its full released inputs."""
        if not self.windows:
            return None
        start = len(part) - self.rows(horizon) + self.base
        first = part["ds"].iat[start]
        # Later inner fits contain the same prefix, so one check suffices.
        if (part["released_at"].iloc[: self.base] >= first).any():
            return first
        if self.check_known and known:
            width = self.width or horizon
            for index in range(
                start, len(part) - width + 1, self.step or width
            ):
                origin = part["ds"].iat[index]
                if (part["known_at"].iloc[: index + width] >= origin).any():
                    return origin
        return None


_MINIMUM = {
    "adida": 1,
    "auto_ces": 1,
    "auto_ets": 1,
    "auto_seasonal": 1,
    "bats": 2,
    "croston": 1,
    "croston_optimized": 1,
    "croston_sba": 1,
    "damped_holt": 2,
    "decomposable": 2,
    "drift": 2,
    "ewma": 1,
    "fft": 2,
    "harmonic": 8,
    "holt": 2,
    "hub": 1,
    "imapa": 1,
    "linear_trend": 2,
    "mean": 1,
    "mfles": 4,
    "naive": 1,
    "prophet": 2,
    "tbats": 2,
    "theta": 2,
    "tsb": 1,
    "zero": 1,
}


def _fixed(name: str, options: dict) -> int | None:
    """Returns the shortest prefix accepted by a single local fit."""
    if name in {"seasonal_mean", "seasonal", "npts", "kernel_npts"}:
        return options.get("period")
    if name in {"seasonal_trend", "holt_winters"}:
        return 2 * options["period"]
    if name in {"moving_average", "rolling_drift", "aggregate_baseline"}:
        return options.get("window")
    if name == "arima":
        order = options["order"]
        season = options["seasonal_order"]
        burn = max(order[i] + season[i] * season[3] for i in (0, 2))
        return 2 + burn + order[1] + season[1] * season[3]
    if name == "ets":
        return 1 if options["code"][-1] == "N" else 2 * options["period"]
    if name == "auto_theta":
        return max(4, 2 * options["period"] if options["seasonality"] else 4)
    if name in {"four_theta", "theta"} and "period" in options:
        seasonal = options.get("seasonality", "") not in (None, "none")
        period = seasonal * (options["period"] or 1)
        return 2 * period if period > 1 else 1
    if name == "kalman":
        return 1 if "system" in options else 3
    return _MINIMUM.get(name)


def state(recipe, series: int = 2, known: int = 1) -> int:
    """Counts burn-in, target columns, trend and exogenous terms."""
    width = 1 if recipe.seasonal else series
    if recipe.seasonal:
        burn = _state_space_fit.burn(recipe.order, recipe.seasonal)
    else:
        burn = max(recipe.order) * width + recipe.difference
    trend = len(_state_space_fit.degrees(recipe.trend))
    return burn + width + trend + (known if recipe.covariates else 0) + 2


def _vector(options: dict, series: int, known: int) -> int:
    """Counts the lags and the unpenalized VARIMA design when applicable."""
    ar, diff, ma = options["order"]
    rows = ma + 2
    if not options["alpha"]:
        width = int(options["constant"]) + series * (known + ar + ma)
        rows = max(rows, width + 1)
    return rows + diff + ar


def neural(recipe) -> int:
    """Accounts for the input context, shifted block and validation blocks."""
    return (
        recipe.context
        + recipe.output_chunk_shift
        + recipe.block_size * (1 + recipe.validation_windows)
    )


def _searched(validation: int | None) -> Requirement:
    """Adds the observations that an ARIMA search reserves, if any."""
    if validation is None:
        return Requirement(3)
    return Requirement(2, windows=1, width=validation, check_known=True)


def resolve(
    name: str, recipe, options: dict, *, series: int = 2, known: int = 0
) -> Requirement | None:
    """Returns a lower bound for a resolved local recipe, when known."""
    if name == "select_four_theta":
        if recipe.windows == "fitted":
            return Requirement(1)
        return Requirement(1, windows=recipe.windows, step=recipe.step)
    if name == "auto_arima":
        return _searched(options["validation"])
    if name == "auto_mfles":
        search = recipe.search
        return Requirement(
            4,
            windows=search.windows,
            width=search.width,
            step=search.stride,
            check_known=True,
        )
    if name == "pretrained":
        return Requirement(recipe.weights.shape[0])
    if name == "demand":
        return Requirement(28, add_leads=True)
    if name in _count_recipes.NAMES or name == "direction":
        base = recipe.model if name == "poisson" else recipe
        recursive = name == "poisson" and base.strategy == "recursive"
        return Requirement(
            base.spec.width + int(recursive), add_leads=not recursive
        )
    if name in {"sarimax", "state_space_arima"}:
        return Requirement(state(recipe, series, known))
    if name == "varima":
        return Requirement(_vector(options, series, known))
    minimum = _fixed(name, options)
    return None if minimum is None else Requirement(minimum)
