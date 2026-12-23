# SPDX-License-Identifier: SUL-1.0
"""Constructs origin-aligned examples and calls native vector objectives."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml import _native
from falak_ml.forecast import _pooled
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _tree_devices
from falak_ml.forecast._boosting_engines import Settings
from falak_ml.forecast.regression import _aligned_inputs, _Regression


@dataclasses.dataclass(frozen=True)
class Design:
    """Holds a fold and the design to score with the resulting estimator."""

    x: np.ndarray
    y: np.ndarray
    query: np.ndarray


@dataclasses.dataclass(frozen=True)
class Units:
    """Average and spread of each series in the history of a fit."""

    ids: tuple[str | int, ...] = ()
    center: tuple[float, ...] = ()
    scale: tuple[float, ...] = ()

    def __post_init__(self):
        sizes = {len(self.ids), len(set(self.ids)), len(self.center)}
        if (
            sizes != {len(self.scale)}
            or not all(isinstance(key, (str, int)) for key in self.ids)
            or not np.isfinite((self.center, self.scale)).all()
            or min(self.scale, default=1) <= 0
        ):
            raise ValueError("Expected one average and spread per series")

    def restore(self, raw: np.ndarray, likelihood: str) -> np.ndarray:
        """Returns raw booster outputs to the units of each series."""
        rows = len(raw) // len(self.ids)
        center = np.repeat(self.center, rows)[:, None]
        scale = np.repeat(self.scale, rows)[:, None]
        with np.errstate(over="ignore", invalid="ignore"):
            if likelihood != "gaussian":
                return raw * scale + center
            # The second output is the logarithm of the standard deviation.
            return np.column_stack(
                (raw[:, :1] * scale + center, raw[:, 1:] + np.log(scale))
            )


def _scaled(panel, scale: bool, fitted: Units) -> tuple[np.ndarray, Units]:
    """Keeps the numbers of a fit and measures only series new to it."""
    values = panel.targets
    ids = panel.keys["unique_id"].iloc[:: panel.horizon].tolist()
    center, spread = np.zeros(len(ids)), np.ones(len(ids))
    if scale:
        _, measured, divisor = _pooled.standardize(values)
        center, spread = measured[:, 0], divisor[:, 0]
        known = dict(zip(fitted.ids, zip(fitted.center, fitted.scale)))
        for row, key in enumerate(ids):
            center[row], spread[row] = known.get(
                key, (center[row], spread[row])
            )
        values = (values - center[:, None]) / spread[:, None]
    return values, Units(tuple(ids), tuple(center), tuple(spread))


def _joint(group: _pooled.Training, inputs: np.ndarray, horizon: int) -> Design:
    """Keeps a row only if all horizon-specific features were then available."""
    size, count = group.targets.shape
    rows = group.origins.shape[1] - horizon
    keep = np.ones((size, rows), dtype=bool)
    for lead in range(1, horizon + 1):
        _, eligible = group.eligible(lead)
        if eligible is not None:
            # All lead designs start at the same origin. Shorter leads
            # have extra rows at the end without a full vector of labels.
            keep &= eligible[:, :rows]
    if not keep.any():
        raise ValueError("No complete training horizon at any released origin")

    width = count - rows - horizon + 1
    slide = np.lib.stride_tricks.sliding_window_view
    targets = slide(group.targets[:, width:], horizon, axis=1)
    known = slide(group.known[:, width:], horizon, axis=1).swapaxes(2, 3)
    *observed, _ = group.features(horizon)
    design = np.concatenate((*observed, known.reshape(size, rows, -1)), axis=2)
    return Design(design[keep], targets[keep], _joint_query(group, inputs))


def _joint_query(group, inputs):
    """Flattens known covariates across the complete forecast vector."""
    size = len(inputs)
    split = inputs.shape[-1] - group.known.shape[-1]
    return np.column_stack(
        (
            group.origins[:, -1],
            inputs[:, 0, :split],
            inputs[:, :, split:].reshape(size, -1),
        )
    )


def _stacked(
    group: _pooled.Training, inputs: np.ndarray, horizon: int
) -> Design:
    """Uses one target per row, with all distribution outputs fit jointly."""
    batch = _pooled.batch([group], range(1, horizon + 1), stacked=True)
    return Design(batch.design, batch.targets, _stacked_query(group, inputs))


def _stacked_query(group, inputs):
    """Expands the latest origin into a separate input row for each lead."""
    horizon = inputs.shape[1]
    leads = np.arange(1, horizon + 1)
    size = len(inputs)
    last = group.origins[:, -1:, :]
    matrix = np.concatenate(
        (
            np.broadcast_to(last, (size, horizon, last.shape[-1])),
            inputs,
            np.broadcast_to(leads[None, :, None], (size, horizon, 1)),
        ),
        axis=2,
    )
    return matrix.reshape(size * horizon, -1)


def query(model, history, future, freq, *, joint, fitted):
    """Builds only the scoring rows, without constructing training targets."""
    panel = features.make_panel(history, future, freq, model.calendar)
    if panel.targets.shape[1] < model.spec.width:
        raise ValueError(
            f"Need at least {model.spec.width} observations per ID."
        )
    values, units = _scaled(panel, model.scale, fitted)
    group, inputs = _aligned_inputs(
        history, future, values, model.spec.history(values), panel.known
    )
    build = _joint_query if joint else _stacked_query
    return panel.keys, build(group, inputs), units


def prepare(
    model: _Regression,
    history: pd.DataFrame,
    future: pd.DataFrame,
    freq: str,
    *,
    joint: bool,
) -> tuple[pd.DataFrame, Design, Units]:
    """Builds a release-aware training frame and validates native precision."""
    panel = features.make_panel(history, future, freq, model.calendar)
    required = model.spec.width + panel.horizon
    if panel.targets.shape[1] < required:
        raise ValueError(f"Need at least {required} observations per ID.")
    values, units = _scaled(panel, model.scale, Units())
    group, inputs = _aligned_inputs(
        history, future, values, model.spec.history(values), panel.known
    )
    build = _joint if joint else _stacked
    design = build(group, inputs, panel.horizon)
    for values in (design.x, design.y, design.query):
        if not (np.abs(values) <= np.finfo(np.float32).max).all():
            raise ValueError(
                "Expected finite features and targets in float32 range"
            )
    if len(design.x) < 2:
        raise ValueError("Need at least two eligible training rows")
    return panel.keys, design, units


def _catboost(library, options, data, likelihood, levels):
    """Fits CatBoost with native vector losses or uncertainty estimation."""
    if likelihood == "joint":
        loss = "MultiRMSE" if data.y.shape[1] > 1 else "RMSE"
    elif likelihood == "gaussian":
        loss = "RMSEWithUncertainty"
    else:
        loss = "MultiQuantile:alpha=" + ",".join(map(str, levels))
    model = library.CatBoostRegressor(
        iterations=int(options.rounds),
        learning_rate=float(options.learning_rate),
        depth=int(options.depth),
        random_seed=int(options.seed),
        allow_writing_files=False,
        verbose=False,
        loss_function=loss,
        **options.placement(data.x.size),
    )
    model.set_params(**options.params or {})
    model.fit(data.x, data.y)
    return model


def _xgboost(library, options, data, likelihood, levels):
    """Uses vector leaves for horizons or the native quantile objective."""
    if likelihood == "joint":
        params = dict(
            objective="reg:squarederror", multi_strategy="multi_output_tree"
        )
    else:
        params = dict(objective="reg:quantileerror", quantile_alpha=levels)
    model = library.XGBRegressor(
        n_estimators=int(options.rounds),
        learning_rate=float(options.learning_rate),
        max_depth=int(options.depth),
        random_state=int(options.seed),
        tree_method="hist",
        **options.placement(data.x.size),
        **params,
    )
    model.set_params(**options.params or {})
    model.fit(data.x, data.y)
    # Forecasts come from tables in main memory, also after a GPU fit.
    model.set_params(device="cpu")
    return model


def train(options, data, likelihood, levels):
    """Fits one estimator with lazy access to its native library."""
    library = _native.load(options.engine)
    fit = _catboost if options.engine == "catboost" else _xgboost
    with _tree_devices.explained(options.engine):
        return fit(library, options, data, likelihood, levels)


def predict(
    options: Settings,
    data: Design,
    likelihood: str,
    levels: tuple[float, ...],
) -> np.ndarray:
    """Fits exactly one model and verifies its native prediction shape."""
    model = train(options, data, likelihood, levels)
    kwargs = {}
    if options.engine == "catboost":
        kwargs = dict(prediction_type="RawFormulaVal", thread_count=1)
    raw = np.asarray(model.predict(data.query, **kwargs), dtype=float)
    width = 2 if likelihood == "gaussian" else len(levels)
    if likelihood == "joint":
        width = data.y.shape[1]
    if width == 1 and raw.ndim == 1:
        raw = raw[:, None]
    if raw.shape != (len(data.query), width) or not np.isfinite(raw).all():
        raise ValueError(
            "Unexpected booster output shape or nonfinite prediction"
        )
    return raw
