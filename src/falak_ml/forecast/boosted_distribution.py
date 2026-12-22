# SPDX-License-Identifier: SUL-1.0
"""Fits one native booster per fold for horizons or marginal distributions."""

from collections import abc
import dataclasses
import os
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtri

from falak_ml.forecast._types import ForecasterBase
from falak_ml.forecast import _boosted_archive, _boosted_trees
from falak_ml.forecast import _boosted_outputs as outputs
from falak_ml.forecast import _distributions, _remote, _validation
from falak_ml.forecast._boosted_schema import Schema
from falak_ml.forecast._boosting_engines import Settings
from falak_ml.forecast._tree_tables import Forest
from falak_ml.forecast.regression import _Regression, regression

# Saved trees follow from the arguments rounds, depth and quantiles.
_FIXED = {
    "booster",
    "depth",
    "grow_policy",
    "max_depth",
    "num_parallel_tree",
    "quantile_alpha",
}


@dataclasses.dataclass(frozen=True)
class BoostedDistribution:
    """Holds per-date marginal distributions from a single model fit."""

    parameters: pd.DataFrame
    levels: tuple[float, ...]
    likelihood: str

    def _table(self, label, labels, matrix):
        if not np.isfinite(matrix).all():
            raise ValueError("Nonfinite distribution forecast")
        grid = self.parameters[["unique_id", "ds"]]
        result = _distributions.expand(grid, label, labels)
        result["prediction"] = matrix.ravel()
        return result

    def quantiles(self) -> pd.DataFrame:
        """Returns quantiles in the probabilistic runner format."""
        levels = np.array(self.levels)
        if self.likelihood == "gaussian":
            values = self.parameters["mean"].to_numpy()[:, None]
            scales = self.parameters["scale"].to_numpy()[:, None]
            with np.errstate(over="ignore"):
                matrix = values + scales * ndtri(levels)
        else:
            matrix = self.parameters[[f"q{q}" for q in levels]].to_numpy()
        return self._table("quantile", levels, matrix)

    def samples(self, samples: int = 256, *, seed: int = 0) -> pd.DataFrame:
        """Draws independent marginals with flat tails for fitted quantiles."""
        count = _validation.positive(samples, "samples")
        if (
            isinstance(seed, (bool, np.timedelta64))
            or not isinstance(seed, (int, np.integer))
            or seed < 0
        ):
            raise ValueError("Expected a nonnegative integer seed")
        rng = np.random.default_rng(seed)
        frame = self.parameters
        shape = (len(frame), count)
        if self.likelihood == "gaussian":
            with np.errstate(over="ignore"):
                matrix = rng.normal(
                    frame["mean"].to_numpy()[:, None],
                    frame["scale"].to_numpy()[:, None],
                    size=shape,
                )
        else:
            columns = [f"q{q}" for q in self.levels]
            matrix = np.vstack(
                [
                    np.interp(rng.random(count), self.levels, row)
                    for row in frame[columns].to_numpy()
                ]
            )
        return self._table("sample", np.arange(count), matrix)


@dataclasses.dataclass(frozen=True)
class _Joint(ForecasterBase):
    """Fits a vector of targets per series and origin."""

    options: Settings
    model: _Regression

    def fit(
        self,
        history: pd.DataFrame,
        *,
        horizon: int,
        freq: str = "D",
        bridge: int = 0,
    ) -> "FittedBooster":
        """Fits reusable numeric trees on a released panel."""
        return _fit(self, history, horizon, freq, bridge)

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Fits one estimator with a complete target vector per origin."""
        keys, design, units = outputs.prepare(
            self.model, history, future, freq, joint=True
        )
        raw = outputs.predict(self.options, design, "joint", ())
        return self.decode(keys, units.restore(raw, "joint"))

    def decode(self, keys, raw):
        """Assigns one column per lead to the rows of the future grid."""
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite booster prediction")
        keys["prediction"] = raw.ravel()
        return keys.sort_index()


@dataclasses.dataclass(frozen=True)
class _Marginal(ForecasterBase):
    """Fits conditional distributions over a lead-indexed panel."""

    options: Settings
    model: _Regression
    likelihood: str
    levels: tuple[float, ...]
    draws: int | None = None

    def distribution(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> BoostedDistribution:
        """Fits once on released history and returns all marginal parameters."""
        keys, design, units = outputs.prepare(
            self.model, history, future, freq, joint=False
        )
        raw = outputs.predict(
            self.options, design, self.likelihood, self.levels
        )
        return self.decode(keys, units.restore(raw, self.likelihood))

    def decode(self, keys, raw):
        """Decodes raw distribution scores."""
        if self.likelihood == "gaussian":
            keys["mean"] = raw[:, 0]
            with np.errstate(over="ignore", under="ignore"):
                scale = np.exp(raw[:, 1])
            if not np.isfinite(scale).all() or (scale <= 0).any():
                raise ValueError("Expected finite positive Gaussian scales")
            keys["scale"] = scale
        else:
            # A joint objective does not guarantee noncrossing estimates.
            columns = [f"q{q}" for q in self.levels]
            keys = pd.concat(
                (
                    keys,
                    pd.DataFrame(
                        np.sort(raw, axis=1), index=keys.index, columns=columns
                    ),
                ),
                axis=1,
            )
        return BoostedDistribution(
            keys.sort_index(), self.levels, self.likelihood
        )

    def fit(
        self,
        history: pd.DataFrame,
        *,
        horizon: int,
        freq: str = "D",
        bridge: int = 0,
    ) -> "FittedBooster":
        """Fits reusable numeric trees on a released panel."""
        return _fit(self, history, horizon, freq, bridge)

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Returns forecasts in the long format expected by probabilistic."""
        fitted = self.distribution(history, future, freq=freq)
        if self.draws is not None:
            return fitted.samples(self.draws, seed=self.options.seed)
        return fitted.quantiles()


def boosted_joint(
    *,
    engine: str = "catboost",
    rounds: int = 100,
    depth: int = 6,
    learning_rate: float = 0.05,
    seed: int = 0,
    params: abc.Mapping[str, Any] | None = None,
    lags: abc.Sequence[int] = (1, 2, 7),
    windows: abc.Sequence[int] = (7,),
    ewm: abc.Sequence[float] = (0.3,),
    calendar: bool = True,
    scale: bool = True,
    devices: int | str = 1,
    device: str | None = None,
) -> _Joint:
    """Predicts all steps together with a native multi-output booster.

    Args:
        engine: catboost for MultiRMSE or xgboost for vector-valued leaves.
        rounds: Number of boosting iterations per fold.
        depth: Maximum tree depth.
        learning_rate: Boosting step size in (0, 1].
        seed: Nonnegative integer for estimator randomness.
        params: More training parameters by the names of the engine, such as
            {"l2_leaf_reg": 10} for CatBoost or {"min_child_weight": 5} for
            XGBoost. They replace the defaults.
        lags: Historical target lags at each origin.
        windows: Window lengths for target rolling means and deviations.
        ewm: Smoothing factors for exponentially weighted target means.
        calendar: Whether to include target-date calendar features.
        scale: Learn each series as its distance from its own average in units
            of its own spread. Without this the largest series decide most
            splits of a panel.
        devices: "all" or a number of NVIDIA GPUs for one model. XGBoost
            uses one GPU.
        device: cpu, cuda or auto, which uses a GPU if there is one.
            Defaults to cpu, or to auto if devices is not 1. A processor
            fit uses every processor.

    Returns:
        A forecaster for run and backtest. Each training row requires all
        labels and all known feature releases through the last predicted lead.
    """
    if engine not in ("catboost", "xgboost"):
        raise ValueError("Expected catboost or xgboost")
    options = Settings(
        engine,
        rounds,
        1,
        depth,
        learning_rate,
        seed,
        devices=devices,
        device=device,
        params=params,
    )
    fixed = sorted(_FIXED & options.params.keys())
    if fixed:
        raise ValueError(
            f"params can't set {fixed[0]!r} here. The arguments rounds, depth "
            "and quantiles decide the size of the trees"
        )
    model = regression(
        strategy="stacked",
        scale=scale,
        lags=lags,
        windows=windows,
        ewm=ewm,
        calendar=calendar,
    )
    return _Joint(options, model)


def boosted_quantiles(
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    *,
    likelihood: str = "quantile",
    **kwargs: Any,
) -> _Marginal:
    """Learns all quantiles or Gaussian parameters in a single native fit.

    Args:
        quantiles: Distinct requested levels in (0, 1). Quantile objectives
            require at least two levels, distinct at engine precision.
        likelihood: quantile for either engine or gaussian for CatBoost.
        **kwargs: Engine, learner and lag options accepted by boosted_joint.

    Returns:
        A forecaster for probabilistic. Call its distribution method on a
        released history and future grid to reuse one fit for several outputs.
    """
    config = boosted_joint(**kwargs)
    if likelihood not in ("quantile", "gaussian"):
        raise ValueError("Expected quantile or gaussian likelihood")
    if likelihood == "gaussian" and config.options.engine != "catboost":
        raise ValueError("Gaussian likelihood requires catboost")
    values = _validation.levels(quantiles)
    if values is None:
        raise ValueError("Expected quantiles")
    levels = tuple(sorted(map(float, values)))
    precision = np.array(levels, dtype=np.float32)
    if likelihood == "quantile" and (
        len(levels) < 2
        or not ((precision > 0) & (precision < 1)).all()
        or len(np.unique(precision)) != len(levels)
    ):
        raise ValueError(
            "Need two or more distinct quantiles in (0, 1) at float32 precision"
        )
    return _Marginal(config.options, config.model, likelihood, levels)


def boosted_samples(*, samples: int = 256, **kwargs: Any) -> _Marginal:
    """Draws independent marginal samples using boosted_quantiles options."""
    count = _validation.positive(samples, "samples")
    return dataclasses.replace(boosted_quantiles(**kwargs), draws=count)


def _restore(settings):
    """Rebuilds only explicitly supported recipes."""
    if "samples" in settings:
        return boosted_samples(**settings)
    if "quantiles" in settings:
        return boosted_quantiles(**settings)
    return boosted_joint(**settings)


@dataclasses.dataclass(frozen=True)
class FittedBooster:
    """Reuses trained numeric trees with fresh lags and known covariates."""

    _recipe: _Joint | _Marginal
    _schema: Schema
    _trees: tuple[Forest, ...]
    _units: outputs.Units

    def _raw(self, history, future):
        future = self._schema.align(history, future)
        keys, query, units = outputs.query(
            self._recipe.model,
            history,
            future,
            self._schema.freq,
            joint=isinstance(self._recipe, _Joint),
            fitted=self._units,
        )
        with np.errstate(over="ignore", invalid="ignore"):
            raw = np.column_stack([tree.predict(query) for tree in self._trees])
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite booster prediction")
        likelihood = getattr(self._recipe, "likelihood", "joint")
        return keys, units.restore(raw, likelihood)

    def predict(
        self, history: pd.DataFrame, future: pd.DataFrame
    ) -> pd.DataFrame:
        """Predicts on a complete future grid without refitting."""
        if isinstance(self._recipe, _Joint):
            return self._recipe.decode(*self._raw(history, future))
        result = self.distribution(history, future)
        if self._recipe.draws is not None:
            return result.samples(
                self._recipe.draws, seed=self._recipe.options.seed
            )
        return result.quantiles()

    def distribution(
        self, history: pd.DataFrame, future: pd.DataFrame
    ) -> BoostedDistribution:
        """Returns updated conditional parameters for a marginal booster."""
        if isinstance(self._recipe, _Joint):
            raise ValueError("A joint point model has no marginal distribution")
        return self._recipe.decode(*self._raw(history, future))

    def save(self, path: str | os.PathLike[str]) -> None:
        """Writes a bounded numeric archive without training examples."""
        _boosted_archive.write(
            path, self._recipe, self._schema, self._trees, self._units
        )

    @classmethod
    @_remote.reads
    def load(
        cls, path: str | os.PathLike[str], *, sha256: str | None = None
    ) -> "FittedBooster":
        """Restores a model without importing the training engine."""
        return cls(*_boosted_archive.read(path, _restore))


def _fit(recipe, history, horizon, freq, bridge):
    """Fits the same native objective and extracts numeric prediction tables."""
    schema, future = Schema.training(history, freq, horizon, bridge)
    count, width = _boosted_archive.dimensions(recipe, schema)
    _, design, units = outputs.prepare(
        recipe.model, history, future, freq, joint=isinstance(recipe, _Joint)
    )
    native = outputs.train(
        recipe.options,
        design,
        getattr(recipe, "likelihood", "joint"),
        getattr(recipe, "levels", ()),
    )
    trees = _boosted_trees.convert(native, recipe.options.engine, count, width)
    return FittedBooster(recipe, schema, trees, units)
