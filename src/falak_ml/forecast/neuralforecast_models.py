# SPDX-License-Identifier: SUL-1.0
"""Trains any NeuralForecast architecture on released panel histories."""

from collections import abc
import contextlib
import copy
import dataclasses
import importlib
import logging
from typing import Any
import warnings

import numpy as np
import pandas as pd

from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _distributions
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _validation

# Reconciles a hierarchy around another network, so it has no forecast alone.
_UNSUPPORTED = frozenset({"HINT"})
_MANAGED = frozenset(
    {
        "h",
        "loss",
        "n_series",
        "futr_exog_list",
        "hist_exog_list",
        "stat_exog_list",
        "alias",
        "accelerator",
        "devices",
    }
)
_QUIET = dict(
    logger=False,
    enable_checkpointing=False,
    enable_model_summary=False,
    enable_progress_bar=False,
)


@contextlib.contextmanager
def _quiet():
    """Hides trainer banners and the provider's own deprecation notices."""
    names = ("lightning_fabric", "pytorch_lightning")
    loggers = [logging.getLogger(name) for name in names]
    levels = [logger.level for logger in loggers]
    try:
        for logger in loggers:
            logger.setLevel(logging.ERROR)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        for logger, level in zip(loggers, levels, strict=True):
            logger.setLevel(level)


def _provider(name: str) -> tuple[Any, Any, Any]:
    """Imports the package and looks up one of its architectures."""
    try:
        with _quiet():
            package = importlib.import_module("neuralforecast")
            models = importlib.import_module("neuralforecast.models")
            losses = importlib.import_module("neuralforecast.losses.pytorch")
    except ImportError as error:
        raise ImportError(
            'Install "falak-ml[neuralforecast]" to train this model.'
        ) from error
    choices = sorted(set(models.__all__) - _UNSUPPORTED)
    if name not in choices:
        raise ValueError(f"Expected an architecture in {choices}")
    return package, getattr(models, name), losses


def _inputs(network: Any, columns: list[str], static: tuple[str, ...]) -> dict:
    """Assigns columns to the covariate roles the architecture can read."""
    if set(static) - set(columns):
        raise ValueError("static must name known features")
    known = [name for name in columns if name not in static]
    roles = {}
    if static:
        if not network.EXOGENOUS_STAT:
            raise ValueError(f"{network.__name__} cannot use static features")
        roles["stat_exog_list"] = list(static)
    if known:
        if network.EXOGENOUS_FUTR:
            roles["futr_exog_list"] = known
        elif network.EXOGENOUS_HIST:
            roles["hist_exog_list"] = known
        else:
            raise ValueError(f"{network.__name__} cannot use known features")
    return roles


def _tables(panel, columns: list[str], freq: str) -> tuple:
    """Builds long training and future tables without padded rows."""
    size, count = panel.targets.shape
    end = panel.keys["ds"].max()
    dates = pd.date_range(
        end=end, periods=count + panel.horizon, freq=_frequencies.rule(freq)
    )
    ids = np.sort(panel.keys["unique_id"].unique())
    table = pd.DataFrame(
        {
            "unique_id": np.repeat(ids, len(dates)),
            "ds": np.tile(dates, size),
            "y": np.pad(
                panel.targets,
                ((0, 0), (0, panel.horizon)),
                constant_values=np.nan,
            ).ravel(),
        }
    )
    table[columns] = panel.known.reshape(len(table), -1)
    ahead = np.tile(np.arange(len(dates)) >= count, size)
    past = table.loc[~ahead & table["y"].notna()]
    return past, table.loc[ahead].drop(columns="y")


@dataclasses.dataclass(frozen=True)
class _Recipe:
    """Keeps plain settings so that saving a predictor needs no network."""

    name: str
    quantiles: tuple[float, ...] | None
    static: tuple[str, ...]
    validation: int
    device: str
    options: dict

    def network(self, panel, columns: list[str]):
        """Builds an untrained network for the horizon and panel at hand."""
        _, network, losses = _provider(self.name)
        settings = dict(_QUIET, input_size=3 * panel.horizon)
        settings.update(_inputs(network, columns, self.static))
        settings.update(copy.deepcopy(self.options))
        if network.MULTIVARIATE:
            settings["n_series"] = len(panel.targets)
        if self.quantiles is None:
            loss = losses.MAE()
        else:
            loss = losses.MQLoss(quantiles=sorted(self.quantiles))
            settings.setdefault("valid_loss", loss)
        model = network(
            h=panel.horizon,
            loss=loss,
            alias="model",
            accelerator=self.device,
            devices=1,
            **settings,
        )
        # PyTorch 2.16 rejects the float that disables learning rate decay.
        model.lr_decay_steps = int(model.lr_decay_steps)
        return model

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Trains on released rows, then forecasts through the last date."""
        columns = [name for name in future if name not in ("unique_id", "ds")]
        panel = features.padded_panel(
            history, future, freq, use_known=bool(columns)
        )
        package, _, _ = _provider(self.name)
        with _quiet():
            network = self.network(panel, columns)
        past, ahead = _tables(panel, columns, freq)
        fixed = None
        if self.static:
            fixed = past.groupby("unique_id")[list(self.static)].first()
            fixed = fixed.reset_index()
            past = past.drop(columns=list(self.static))
        with _quiet():
            trainer = package.NeuralForecast(models=[network], freq=freq)
            trainer.fit(past, static_df=fixed, val_size=self.validation)
            table = trainer.predict(futr_df=ahead)
        table = table.sort_values(["unique_id", "ds"])
        values = table.drop(columns=["unique_id", "ds"]).to_numpy(float)
        levels = 1 if self.quantiles is None else len(self.quantiles)
        if values.shape != (len(future), levels):
            raise ValueError("Unexpected NeuralForecast output shape.")
        if not np.isfinite(values).all():
            raise ValueError("NeuralForecast returned non-finite predictions.")
        values = values[np.argsort(panel.keys.index)]
        rows = panel.keys.sort_index().set_axis(future.index)
        if self.quantiles is None:
            return rows.assign(prediction=values.ravel())
        # Levels are trained separately, so nearby ones can cross.
        ranks = np.argsort(np.argsort(self.quantiles))
        values = np.sort(values, axis=1)[:, ranks]
        rows = _distributions.expand(rows, "quantile", np.array(self.quantiles))
        return rows.assign(prediction=values.ravel())


def _recipe(name, quantiles, static, validation, device, options) -> _Recipe:
    """Checks the arguments that do not depend on the panel."""
    if not isinstance(name, str) or name in _UNSUPPORTED:
        raise ValueError(f"Cannot train {name} on its own.")
    managed = _MANAGED.intersection(options)
    if managed:
        raise ValueError(f"Falak sets {sorted(managed)} from the data.")
    if isinstance(static, str):
        raise ValueError("static must be a sequence of column names.")
    if device not in ("cpu", "gpu", "auto"):
        raise ValueError("Expected device 'cpu', 'gpu' or 'auto'.")
    if validation != 0:
        validation = _validation.positive(validation, "validation")
    return _Recipe(name, quantiles, tuple(static), validation, device, options)


def neuralforecast_model(
    name: str,
    *,
    static: abc.Sequence[str] = (),
    validation: int = 0,
    device: str = "cpu",
    **options: Any,
) -> Forecaster:
    """Trains a NeuralForecast architecture and returns point forecasts.

    One network learns from every series. It trains again at each forecast
    date, so set max_steps to fit the time available.

    Args:
        name: Class name in neuralforecast.models, such as "iTransformer",
            "TimesNet", "TimeXer", "TimeMixer" or "xLSTM".
        static: Known features that stay constant within a series.
        validation: Last steps of each series held out for early stopping.
        device: Use "cpu", "gpu" or "auto".
        **options: Further arguments of the architecture. The default
            input_size is three times the horizon.

    Returns:
        A point model for run() and Predictor. The remaining known features
        go to the network as future inputs, or as past inputs if the
        architecture reads only those.
    """
    return _recipe(name, None, static, validation, device, options)


def neuralforecast_quantiles(
    name: str,
    *,
    quantiles: abc.Sequence[float] = (0.1, 0.5, 0.9),
    static: abc.Sequence[str] = (),
    validation: int = 0,
    device: str = "cpu",
    **options: Any,
) -> Forecaster:
    """Trains a NeuralForecast architecture on the pinball loss.

    Args:
        name: Class name in neuralforecast.models.
        quantiles: Distinct probabilities in the desired output order.
        static: Known features that stay constant within a series.
        validation: Last steps of each series held out for early stopping.
        device: Use "cpu", "gpu" or "auto".
        **options: Further arguments of the architecture.

    Returns:
        A model for probabilistic() and auto_quantiles(). Crossing levels
        are sorted at each date.
    """
    levels = _validation.levels(quantiles)
    if levels is None:
        raise ValueError("Quantiles are required.")
    levels = tuple(levels.tolist())
    return _recipe(name, levels, static, validation, device, options)
