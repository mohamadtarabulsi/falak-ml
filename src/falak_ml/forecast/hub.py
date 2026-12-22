# SPDX-License-Identifier: SUL-1.0
"""Name a published model by its ID so that a saved predictor can reload it."""

from collections import abc
import dataclasses
import functools
import importlib
import inspect
import json
from typing import Any

import pandas as pd

from falak_ml.forecast import _checkpoint_forecast
from falak_ml.forecast import _chronos_source
from falak_ml.forecast import _devices
from falak_ml.forecast import _hub_devices
from falak_ml.forecast._types import Forecaster, ForecasterBase
from falak_ml.forecast import _validation
from falak_ml.forecast import chronos
from falak_ml.forecast import patchtstfm
from falak_ml.forecast import t0
from falak_ml.forecast import tirex
from falak_ml.forecast import toto
from falak_ml.forecast import toto1

# Point factory, quantile factory and pinned commits of each family.
_FAMILIES = {
    "chronos": (
        chronos.chronos_model,
        chronos.chronos_quantiles,
        _chronos_source.REVISIONS,
    ),
    "patchtstfm": (
        patchtstfm.patchtstfm_model,
        patchtstfm.patchtstfm_quantiles,
        patchtstfm.REVISIONS,
    ),
    "t0": (t0.t0_model, t0.t0_quantiles, t0.REVISIONS),
    "tirex2": (tirex.tirex2_model, tirex.tirex2_quantiles, tirex.REVISIONS),
    "toto": (toto.toto_model, toto.toto_quantiles, toto.REVISIONS),
    "toto1": (toto1.toto1_model, toto1.toto1_quantiles, toto1.REVISIONS),
}


def _gpus() -> int:
    """Counts the GPUs that PyTorch can use, none if it is not installed."""
    try:
        return importlib.import_module("torch").cuda.device_count()
    except ImportError:
        return 0


@dataclasses.dataclass(frozen=True, eq=False)
class HubModel(ForecasterBase):
    """A recipe stored as a model ID, commit and inference options.

    Attributes:
        name: Model family.
        quantiles: Sorted probabilities, or None for a point forecast.
    """

    name: str
    quantiles: tuple[float, ...] | None
    _settings: str

    def descriptor(self) -> dict[str, Any]:
        """Returns the factory arguments, including the pinned commit."""
        return json.loads(self._settings)

    def arguments(self) -> dict[str, Any]:
        """Returns JSON-safe arguments that rebuild this recipe anywhere.

        A number of GPUs becomes "all", since the next computer may have
        fewer of them.
        """
        levels = None if self.quantiles is None else list(self.quantiles)
        options = self.descriptor()
        if "devices" in options and options["device"] != "cpu":
            options["devices"] = "all"
        return dict(options, name=self.name, quantiles=levels)

    @property
    def joint(self) -> bool:
        """Returns whether a forecast can depend on the other series."""
        options = self.descriptor()
        return bool(options.get("joint") or options.get("cross_learning"))

    @functools.cached_property
    def _names(self) -> list[str]:
        """Finds the devices of this computer that the settings ask for."""
        options = self.descriptor()
        device, devices = options["device"], options.get("devices", 1)
        found = _gpus() if devices != 1 or device == "auto" else 0
        return _devices.names(device, devices, found)

    @functools.cached_property
    def _pool(self) -> _hub_devices.Pool:
        """Starts a process per device, which load the weights once."""
        options = self.descriptor()
        del options["devices"]
        options["device"] = self._names[0].partition(":")[0]
        settings = json.dumps(options, sort_keys=True)
        single = dataclasses.replace(self, _settings=settings)
        return _hub_devices.Pool(single, self._names)

    def _spread(
        self, history: pd.DataFrame, future: pd.DataFrame, freq: str
    ) -> pd.DataFrame:
        """Forecasts on all devices, keeping whole batches together."""
        options = self.descriptor()
        block = options.get("batch_size", 1)
        if options.get("covariates"):
            # Chronos counts every covariate as one more member of a batch.
            block = -(-block // (len(future.columns) - 1))
        try:
            return self._pool.forecast(history, future, freq, block)
        except Exception:
            # The next forecast starts new processes.
            self.__dict__.pop("_pool", None)
            raise

    @functools.cached_property
    def _predict(self) -> Forecaster:
        """Builds the factory once so that its weights load once."""
        options = self.descriptor()
        checkpoint = options.pop("checkpoint")
        options.pop("devices", None)
        if options["device"] == "auto":
            options["device"] = self._names[0].partition(":")[0]
        median, distribution, _ = _FAMILIES[self.name]
        if self.quantiles is None:
            return median(checkpoint, **options)
        return distribution(checkpoint, quantiles=self.quantiles, **options)

    def __getstate__(self) -> dict[str, Any]:
        """Leaves downloaded weights out of copies and object files."""
        fields = dataclasses.fields(self)
        return {field.name: getattr(self, field.name) for field in fields}

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Forecasts all series in one call, downloading weights if needed."""
        if len(self._names) > 1 and history["unique_id"].nunique() > 1:
            return self._spread(history, future, freq)
        if self.name == "toto" and not self.joint:
            return _checkpoint_forecast.by_length(
                self._predict, history, future, freq
            )
        return self._predict(history, future, freq=freq)


def hub_model(
    name: str,
    checkpoint: str,
    *,
    quantiles: abc.Sequence[float] | None = None,
    devices: int | str = 1,
    **options: Any,
) -> HubModel:
    """Selects a published pretrained model for a predictor or comparison.

    Falak pins one commit per model ID and downloads the weights on the first
    forecast. An archive keeps the ID and commit, so it reloads anywhere with
    the provider package and access to the weights.

    Args:
        name: Model family: chronos, patchtstfm, t0, tirex2, toto or toto1.
        checkpoint: Official model ID, such as "amazon/chronos-3-small".
        quantiles: Probabilities for a quantile recipe. Omit for a point
            forecast: the median, or the mean from patchtstfm and toto1.
        devices: "all" splits the series over every NVIDIA GPU, a number over
            that many. Each one holds a copy of the model. device="auto", the
            default for several devices, also accepts computers without a GPU.
        **options: Inference options of the family's model factory.

    Returns:
        A recipe for Predictor, run, probabilistic or auto_quantiles.
    """
    if not isinstance(name, str) or name not in _FAMILIES:
        raise ValueError(f"Expected a model family in {sorted(_FAMILIES)}")
    devices, device = _devices.choose(devices, options.get("device"))
    options["device"] = device
    if devices != 1 and options.get("joint"):
        raise ValueError(
            "joint=True reads all series together on one device. Omit devices."
        )
    median, _, revisions = _FAMILIES[name]
    if not isinstance(checkpoint, str) or checkpoint not in revisions:
        raise ValueError(f"Expected a model ID in {sorted(revisions)}")
    levels = _validation.levels(quantiles)
    arguments = inspect.signature(median).bind(checkpoint, **options)
    arguments.apply_defaults()
    settings = dict(arguments.arguments)
    if settings["revision"] is None:
        settings["revision"] = revisions[checkpoint]
    if devices != 1:
        settings["devices"] = devices
    model = HubModel(
        name,
        None if levels is None else tuple(sorted(levels.tolist())),
        json.dumps(settings, allow_nan=False, sort_keys=True),
    )
    # The factory validates its options without loading any weights.
    _ = model._predict  # pylint: disable=protected-access
    return model
