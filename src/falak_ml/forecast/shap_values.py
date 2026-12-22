# SPDX-License-Identifier: SUL-1.0
"""Explains fitted forecasts relative to a sample of training design rows."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _shap_values
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.fitted import FittedRegression, PreparedRegression

# Adapters here read the fitted design, estimator and rescaling state together.
# pylint: disable=protected-access

_KEYS = ["unique_id", "ds", "horizon"]


@dataclasses.dataclass
class _Features:
    """Keeps all dummy columns of one categorical feature together."""

    names: list[str]
    players: np.ndarray
    starts: list[int]
    labels: dict[int, tuple]

    @classmethod
    def from_model(cls, fitted: FittedRegression) -> _Features:
        """Groups the one-hot blocks in training column order."""
        columns = fitted.feature_names
        names, players, starts = [], [], []
        labels = {}
        categories = iter(fitted.categories.items())
        while len(players) < len(columns):
            starts.append(len(players))
            name = columns[len(players)]
            count = 1
            if name.startswith("category_"):
                key, levels = next(categories)
                name = f"category_{key}"
                labels[len(names)] = levels
                count = len(levels)
            players.extend([len(names)] * count)
            names.append(name)
        return cls(names, np.array(players), starts, labels)

    def values(self, row: np.ndarray) -> list:
        """Decodes category values and keeps numeric estimator inputs."""
        values = row[self.starts].tolist()
        for player, levels in self.labels.items():
            start = self.starts[player]
            values[player] = levels[np.argmax(row[start : start + len(levels)])]
        return values


def _validate(
    fitted: FittedRegression, background: PreparedRegression, seed: int
) -> None:
    """Rejects mismatched training designs and future reference rows."""
    if not isinstance(fitted, FittedRegression):
        raise TypeError("Expected a FittedRegression")
    if not isinstance(background, PreparedRegression):
        raise TypeError("Use preprocess_regression for the background")
    if background._origin > fitted.origin:
        raise ValueError("Background extends beyond the forecast origin")
    trained, source = fitted._model, background._model
    if (
        background._transformation is not None
        or background._schema != fitted._schema
        or tuple(background._leads) != tuple(fitted._leads)
        or source.strategy != trained.strategy
        or source.spec != trained.spec
        or source.scale != trained.scale
        or source.calendar != trained.calendar
        or fitted.feature_names != background.feature_names
    ):
        raise ValueError("Expected the original prepared training design")
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or seed < 0
    ):
        raise ValueError("seed must be a nonnegative integer")


def _designs(
    fitted: FittedRegression, horizon: int | None, future: DataSource | None
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Captures the forecasting path, including recursive lag feedback."""
    rows = []

    def capture(frame: pd.DataFrame) -> pd.DataFrame:
        rows.append(frame.copy())
        return frame

    forecasts = fitted.predict(horizon, future=future, before_predict=capture)
    if fitted._model.strategy != "direct":
        rows = [pd.concat(rows)]
    return forecasts, rows


def _explain(
    fitted: FittedRegression,
    features: _Features,
    forecasts: pd.DataFrame,
    design: pd.DataFrame,
    game: _shap_values.Game,
) -> pd.DataFrame:
    """Converts local contributions to each series' original target units."""
    positions = pd.MultiIndex.from_frame(forecasts[_KEYS]).get_indexer(
        design.index
    )
    targets = forecasts.iloc[positions]
    ids = positions // (len(forecasts) // len(fitted._ids))
    scale = fitted._context.scale.ravel()[ids]
    center = fitted._context.center.ravel()[ids]
    rows = design.to_numpy(dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        base = game.base * scale + center
        effects = np.stack([game.contributions(row) for row in rows])
        effects *= scale[:, None]
        total = base + effects.sum(axis=1)
    if not np.isfinite(effects).all() or not np.allclose(
        total, targets["prediction"], rtol=1e-7, atol=1e-8
    ):
        raise ValueError(
            "Contributions did not reproduce predictions. Use a deterministic "
            "regressor that predicts each row independently."
        )

    repeated = targets.index.repeat(len(features.names))
    result = forecasts.loc[repeated].copy()
    result["feature"] = features.names * len(rows)
    result["value"] = [value for row in rows for value in features.values(row)]
    result["base_value"] = np.repeat(base, len(features.names))
    result["contribution"] = effects.ravel()
    result["method"] = game.method
    result["n_background"] = len(game.background)
    return result


def _games(fitted, background, features, max_background, permutations, seed):
    """Creates a reusable positive-weight reference sample per estimator."""
    limit = _validation.positive(max_background, "max_background")
    count = _validation.positive(permutations, "permutations")
    rng = np.random.default_rng(seed)
    for i, batch in enumerate(background._batches()):
        reference = batch.design
        if len(reference) != fitted.training_rows[i]:
            raise ValueError("Expected the original training row counts")
        if batch.weights is not None:
            reference = reference[batch.weights > 0]
        if len(reference) > limit:
            sample = rng.choice(len(reference), size=limit, replace=False)
            reference = reference[sample]
        yield _shap_values.Game(
            fitted._estimators[i], reference, features.players, count, seed
        )


def shap_values(
    fitted: FittedRegression,
    background: PreparedRegression,
    horizon: int | None = None,
    *,
    future: DataSource | None = None,
    max_background: int = 64,
    permutations: int = 128,
    seed: int = 0,
) -> pd.DataFrame:
    """Computes interventional Shapley values for fitted point forecasts.

    Args:
        fitted: A fitted regression, including updated or restored models.
        background: Original result of preprocess_regression used for fitting.
            Each estimator uses a uniform sample of its positive-weight rows.
        horizon: Last forecast lead to explain. Defaults to the fitted horizon.
        future: Covariates passed to fitted.predict with normal release checks.
        max_background: Maximum number of reference rows per estimator.
        permutations: Number of random orders for generic estimators with more
            than eight features. Affine and supported tree models are exact.
        seed: Nonnegative seed for sampling rows and feature orders.

    Returns:
        One row per forecast and feature. Add the contributions to one copy
        of base_value to recover prediction in the original units. The value
        column records the estimator input, including scaled target lags and
        the original labels of grouped categorical features.

    Raises:
        TypeError: For incompatible fitted or prepared objects.
        ValueError: For incompatible designs, invalid settings, missing future
            inputs, or an estimator that fails the additivity check.
    """
    _validate(fitted, background, seed)
    features = _Features.from_model(fitted)
    games = _games(
        fitted, background, features, max_background, permutations, seed
    )
    forecasts, designs = _designs(fitted, horizon, future)
    # A shorter forecast can use a prefix of the fitted direct estimators.
    results = [
        _explain(fitted, features, forecasts, rows, game)
        for rows, game in zip(designs, games)
    ]
    return pd.concat(results).sort_index(kind="stable").reset_index(drop=True)
