# SPDX-License-Identifier: SUL-1.0
"""Runs pretrained models that turn photos and passages into vectors."""

from collections import abc
import dataclasses
import functools
import importlib
import importlib.util
import pathlib
import typing
from typing import Any

import numpy as np

from falak_ml.tables import media_settings

_FILES = ("*.json", "*.txt", "*.model", "*.jinja", "*.safetensors")
_UNUSED = ("onnx/*", "openvino/*", "open_clip*", "coreml/*")


class Embedder(typing.Protocol):
    """Turns prepared inputs into one row of numbers each.

    Attributes:
        key: Identifies the weights in the cache, or nothing to skip it.
        batch: Inputs to run at once.
    """

    key: str | None
    batch: int

    def prepare(self, item: Any) -> Any:
        """Gets one photo or passage ready. Runs in several threads."""

    def run(self, items: list) -> np.ndarray:
        """Returns one row of numbers per prepared input."""


class Own:
    """Calls a function supplied by the user."""

    key = None
    batch = 32

    def __init__(self, function: abc.Callable):
        self._function = function

    def prepare(self, item: Any) -> Any:
        """Passes the input on."""
        return item

    def run(self, items: list) -> np.ndarray:
        """Checks that the function returned one row per input."""
        found = np.asarray(self._function(items), dtype=np.float32)
        if found.ndim != 2 or len(found) != len(items):
            raise ValueError(
                f"Your model returned the shape {found.shape} for "
                f"{len(items)} inputs. Expected one row of numbers each."
            )
        return found


def installed(model: media_settings.MediaModel) -> bool:
    """Returns whether the library that runs a model can be imported."""
    return importlib.util.find_spec(model.library) is not None


def _library(model: media_settings.MediaModel) -> Any:
    try:
        return importlib.import_module(model.library)
    except ImportError as error:
        extra = media_settings.EXTRAS[model.library]
        raise ImportError(
            f"{model.name} needs: python -m pip install 'falak-ml[{extra}]'"
        ) from error


@functools.lru_cache(maxsize=4)
def _download(model: media_settings.MediaModel) -> pathlib.Path:
    """Fetches the weights once and returns their folder.

    Only safetensors files are used, which can't run code.
    """
    hub = importlib.import_module("huggingface_hub")
    try:
        folder = hub.snapshot_download(
            model.repository,
            revision=model.revision,
            allow_patterns=_FILES,
            ignore_patterns=_UNUSED,
        )
    # The Hub client raises errors of several libraries for a lost network.
    except Exception as error:
        raise ValueError(
            f"Couldn't download {model.name} ({model.repository}, revision "
            f"{model.revision[:12]}) from huggingface.co: {error}. Connect "
            "to the internet once, or copy the Hugging Face cache folder "
            "from a computer that has it."
        ) from error
    folder = pathlib.Path(folder)
    if not any(folder.rglob("*.safetensors")):
        raise ValueError(f"{model.repository} has no safetensors weights")
    return folder


def pinned(model: media_settings.MediaModel) -> media_settings.MediaModel:
    """Downloads a model and replaces a name such as main by its commit.

    Raises:
        ImportError: The library that runs the model is missing.
        ValueError: The model can't be downloaded.
    """
    _library(model)
    return dataclasses.replace(model, revision=_download(model).name)


def _device(chosen: str | None) -> str:
    """Prefers a GPU."""
    if chosen is not None:
        return chosen
    torch = importlib.import_module("torch")
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _short(device: str) -> Any:
    """Picks 16-bit numbers where the hardware computes them faster.

    In our tests they changed vectors by 0.3 to 3 percent, or 9 percent for
    mobilenet-small, and most models ran 1.5 to 3 times as fast. Other
    processors would be slower with them.
    """
    torch = importlib.import_module("torch")
    if device.startswith("cuda"):
        ready = torch.cuda.is_bf16_supported()
        return torch.bfloat16 if ready else torch.float16
    ready = getattr(torch.cpu, "_is_avx512_bf16_supported", bool)
    return torch.bfloat16 if device == "cpu" and ready() else None


class _Network:
    """Shares the device, the precision and the cache key."""

    batch = 32

    def __init__(self, model: media_settings.MediaModel, device: str | None):
        self._torch = importlib.import_module("torch")
        self._device = _device(device)
        self._short = _short(self._device)
        self.key = f"{model.repository}@{model.revision}{model.options}"

    def _forward(self, function: abc.Callable, *inputs, **options) -> Any:
        """Runs without gradients, in short numbers where they are faster."""
        kind = self._device.partition(":")[0]
        with (
            self._torch.inference_mode(),
            self._torch.autocast(
                kind, dtype=self._short, enabled=self._short is not None
            ),
        ):
            return function(*inputs, **options)


class Photos(_Network):
    """Runs a timm image model without its classification layer."""

    def __init__(self, model: media_settings.MediaModel, device: str | None):
        timm = _library(model)
        super().__init__(model, device)
        options = dict(model.options)
        self._model = timm.create_model(
            f"local-dir:{_download(model)}",
            pretrained=True,
            num_classes=0,
            **options,
        )
        self._model.eval().to(self._device)
        shape = timm.data.resolve_model_data_config(self._model)
        if "img_size" in options:
            shape["input_size"] = (3, options["img_size"], options["img_size"])
        self._shrink = timm.data.create_transform(**shape, is_training=False)

    def prepare(self, item: Any) -> Any:
        """Scales a photo to the size the model expects."""
        return self._shrink(item)

    def run(self, items: list) -> np.ndarray:
        """Returns one vector per photo."""
        batch = self._torch.stack(items).to(self._device)
        found = self._forward(self._model, batch)
        return found.float().cpu().numpy()


class Sentences(_Network):
    """Runs a sentence-transformers model."""

    def __init__(self, model: media_settings.MediaModel, device: str | None):
        library = _library(model)
        super().__init__(model, device)
        self._prompt = dict(model.options).get("prompt")
        self._model = library.SentenceTransformer(
            str(_download(model)),
            device=self._device,
            model_kwargs={"dtype": self._torch.float32},
        )

    def prepare(self, item: str) -> str:
        """Passes the text on, as the model splits it into words itself."""
        return item

    def run(self, items: list[str]) -> np.ndarray:
        """Returns one vector per passage."""
        found = self._forward(
            self._model.encode,
            items,
            prompt=self._prompt,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(found, dtype=np.float32)


class Words:
    """Runs a model2vec model, which averages one vector per word."""

    # Looking a text up in the cache would take as long as reading it.
    key = None
    batch = 1024

    def __init__(self, model: media_settings.MediaModel, device: str | None):
        del device  # The model is a table of numbers and needs no GPU.
        kind = _library(model).StaticModel
        self._model = kind.from_pretrained(str(_download(model)))

    def prepare(self, item: str) -> str:
        """Passes the text on."""
        return item

    def run(self, items: list[str]) -> np.ndarray:
        """Returns one vector per passage."""
        return np.asarray(self._model.encode(items), dtype=np.float32)


_KINDS = {
    "timm": Photos,
    "sentence_transformers": Sentences,
    "model2vec": Words,
}


@functools.lru_cache(maxsize=2)
def _started(model: media_settings.MediaModel, device: str | None) -> Embedder:
    """Keeps the last models in memory."""
    return _KINDS[model.library](model, device)


def load(
    chosen: media_settings.MediaModel | abc.Callable, device: str | None
) -> Embedder:
    """Starts a listed model or wraps the user's own function."""
    return Own(chosen) if callable(chosen) else _started(chosen, device)
