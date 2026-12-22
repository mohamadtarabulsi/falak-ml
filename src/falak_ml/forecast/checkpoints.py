# SPDX-License-Identifier: SUL-1.0
"""Explicit bindings between saved forecast recipes and local model weights."""

from collections import abc
import dataclasses
import functools
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import pandas as pd

from falak_ml.forecast._types import Forecaster, ForecasterBase
from falak_ml.forecast import catalog

_FACTORIES = {
    "chronos": catalog.chronos_model,
    "patchtstfm": catalog.patchtstfm_model,
    "t0": catalog.t0_model,
    "timesfm": catalog.timesfm_model,
    "timesfm3": catalog.timesfm3_model,
    "tirex": catalog.tirex_model,
    "tirex2": catalog.tirex2_model,
    "toto": catalog.toto_model,
    "toto1": catalog.toto1_model,
}
NAMES = frozenset(_FACTORIES)
_LICENSE = "acknowledge_license"


def _fingerprint(name, folder):
    """Hashes each file that can influence local inference."""
    files = ["config.json", "model.safetensors"]
    if name == "tirex":
        files = ["model.ckpt"]
    elif name == "chronos":
        if (folder / "adapter_config.json").exists():
            raise ValueError("Expected a complete Chronos checkpoint")
        if (folder / "generation_config.json").exists():
            files.append("generation_config.json")
    digests = {}
    for filename in files:
        path = folder / filename
        if not path.is_file():
            raise ValueError(f"Missing local checkpoint file {filename}")
        with path.open("rb") as stream:
            digests[filename] = hashlib.file_digest(
                stream, "sha256"
            ).hexdigest()
    return digests


def _canonical(value):
    """Distinguishes Boolean, integer and floating point settings."""
    return json.dumps(value, allow_nan=False, sort_keys=True)


def _identity(settings):
    """Leaves out the license answer, which older archives store as False."""
    options = settings.get("options")
    if isinstance(options, dict):
        options = {k: v for k, v in options.items() if k != _LICENSE}
    return _canonical({**settings, "options": options})


@dataclasses.dataclass(frozen=True, eq=False)
class Checkpoint(ForecasterBase):
    """A caller-selected local model that can be rebound after loading."""

    name: str
    _folder: Path = dataclasses.field(repr=False)
    _settings: str
    _predict: Forecaster = dataclasses.field(repr=False)

    @property
    def joint(self) -> bool:
        """Returns whether forecasts condition on peer observations."""
        options = self.descriptor()["options"]
        return options.get("joint", False) or options.get(
            "cross_learning", False
        )

    def descriptor(self) -> dict[str, Any]:
        """Returns the options and digests without a filesystem path."""
        return json.loads(self._settings)

    def verify(self) -> None:
        """Checks that the caller still has the same local model."""
        if self.descriptor()["files"] != _fingerprint(self.name, self._folder):
            raise ValueError("Local checkpoint files have changed")

    @functools.cached_property
    def _model(self):
        """Rechecks the files before the provider first loads its weights."""
        self.verify()
        return self._predict

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        return self._model(history, future, freq=freq)


def checkpoint_model(name: str, folder: Path, **options: Any) -> Checkpoint:
    """Binds a local foundation model for forecasting and predictor archives.

    Args:
        name: Model family, such as "chronos" or "timesfm".
        folder: Local checkpoint directory. Keep its files unchanged during use.
        **options: Inference options of the corresponding model factory.

    Returns:
        A forecast recipe. Supply the same recipe or an equivalent local copy
        in the checkpoints argument of Predictor.load after saving.
    """
    if not isinstance(name, str) or name not in NAMES:
        raise ValueError(f"Expected a model family in {sorted(NAMES)}")
    if not isinstance(folder, Path) or not folder.is_dir():
        raise ValueError("Expected a local checkpoint directory as a Path")
    if "revision" in options:
        raise ValueError("Local checkpoints do not take a revision")
    folder = folder.resolve()
    factory = _FACTORIES[name]
    parameters = inspect.signature(factory).bind(folder, **options)
    parameters.apply_defaults()
    settings = parameters.arguments
    del settings["checkpoint"], settings["revision"]
    prediction = factory(folder, **settings)
    files = _fingerprint(name, folder)
    if name == "tirex" and files["model.ckpt"] != settings["sha256"]:
        raise ValueError("TiRex checkpoint SHA-256 mismatch")
    return Checkpoint(
        name,
        folder,
        _canonical(dict(files=files, options=settings)),
        prediction,
    )


def resolve(
    descriptor: abc.Mapping[str, Any], checkpoints: abc.Iterable[object]
) -> Checkpoint:
    """Matches a local recipe without interpreting archive paths."""
    for recipe in checkpoints:
        if (
            isinstance(recipe, Checkpoint)
            and descriptor["name"] == recipe.name
            and _identity(descriptor["parameters"])
            == _identity(recipe.descriptor())
        ):
            recipe.verify()
            return recipe
    name = descriptor["name"]
    raise ValueError(f"Supply a matching local {name} recipe in checkpoints")
