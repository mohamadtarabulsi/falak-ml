# SPDX-License-Identifier: SUL-1.0
"""Resolves official Chronos snapshots and loads safetensors locally."""

import importlib
import json
import pathlib
import re
from typing import Any

DEFAULT = "autogluon/chronos-2-small"
# Pin weights separately from the chronos-forecasting package version.
REVISIONS = {
    "amazon/chronos-2": "915ec4364a8c2ad819c5cbfaf17fb092943969b0",
    "amazon/chronos-3": "b65dbfd2bd25406babf520e5da5a13a5e94beca2",
    "amazon/chronos-3-base": "b65dbfd2bd25406babf520e5da5a13a5e94beca2",
    "amazon/chronos-3-large": "712f5c0eb6bb6a182ae2a6e2c74a13f5e9698b66",
    "amazon/chronos-3-mini": "beab35ff4ac40b6a0c1c814cc2911c87af64cc2f",
    "amazon/chronos-3-small": "970fce788f2d59b637d65c748afc6e6ee580a14c",
    "amazon/chronos-3-tiny": "54f1ce6f9b179e4d276c025ba91ccb17c93df235",
    "amazon/chronos-bolt-base": "64e60f42d25e2774fb7b95e1f6ea8d9999d6dcd3",
    "amazon/chronos-bolt-mini": "45d786f01ea3f5a3aa89da750b4ffc276122e111",
    "amazon/chronos-bolt-small": "a910a04544e1ca518777f0ebc30f0ca2a0ea08bb",
    "amazon/chronos-bolt-tiny": "b2a474ce261ca45f27a2113e01fc731cf34f9095",
    "amazon/chronos-t5-base": "532b2355ce68626be9929d01754c8cd9def1f06d",
    "amazon/chronos-t5-large": "8959a67124eaa6219911b50c06d832c64c541836",
    "amazon/chronos-t5-mini": "dfd63b70f89d0839c6475db37fc86a52f166ab32",
    "amazon/chronos-t5-small": "9f3b5a35068afff053d560264a07c79f8f777a53",
    "amazon/chronos-t5-tiny": "66d386d445a0bec4ac959388767900d8157f72f7",
    "autogluon/chronos-2-small": "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a",
    "autogluon/chronos-2-synth": "3607918a9fd027d5c465d8213e46b98e2c041cea",
}
_TYPES = {
    "ChronosPipeline": ("t5", "T5ForConditionalGeneration"),
    "ChronosBoltPipeline": ("t5", "ChronosBoltModelForForecasting"),
    "Chronos2Pipeline": ("t5", "Chronos2Model"),
    "Chronos3Pipeline": ("chronos3", "Chronos3Model"),
}
_FILES = ("config.json", "model.safetensors", "generation_config.json")


def _advice(checkpoint) -> str:
    """Names the ID to use instead of one that Falak does not know."""
    name = str(checkpoint).removeprefix("autogluon/")
    if (known := f"amazon/{name}") in REVISIONS:
        # AutoGluon keeps copies of these files under its own name.
        return f"Use {known!r}, the original name of these weights."
    names = ", ".join(REVISIONS)
    return (
        f"Pass a folder as a pathlib.Path, or use one of these names: {names}."
    )


def resolve(checkpoint: str | pathlib.Path, revision: str | None) -> str | None:
    """Resolves an official model ID at a fixed revision or an explicit path."""
    if isinstance(checkpoint, pathlib.Path):
        if revision is not None:
            raise ValueError("A local checkpoint cannot take a revision.")
        return None
    if not isinstance(checkpoint, str) or checkpoint not in REVISIONS:
        raise ValueError(
            f"Unknown Chronos model {checkpoint!r}. {_advice(checkpoint)}"
        )
    if revision is None:
        return REVISIONS[checkpoint]
    if not isinstance(revision, str) or not re.fullmatch(
        "[a-f0-9]{40}", revision
    ):
        raise ValueError("Expected a 40-character lowercase commit revision.")
    return revision


def inspect_checkpoint(folder: pathlib.Path) -> str:
    """Verifies an approved architecture and safe weights."""
    if not all((folder / name).is_file() for name in _FILES[:2]):
        raise ValueError("Chronos requires config.json and model.safetensors.")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if (
        not isinstance(config, dict)
        or not isinstance(config.get("chronos_config"), dict)
        or "auto_map" in config
        or "quantization_config" in config
        or "configuration_files" in config
        or (folder / "adapter_config.json").exists()
    ):
        raise ValueError("Expected a plain Chronos checkpoint configuration.")
    family = config.get("chronos_pipeline_class", "ChronosPipeline")
    if not isinstance(family, str) or family not in _TYPES:
        raise ValueError("Unsupported Chronos pipeline.")
    model_type, architecture = _TYPES[family]
    if config.get("model_type") != model_type or config.get(
        "architectures"
    ) != [architecture]:
        raise ValueError("Unexpected Chronos architecture.")
    if family == "ChronosPipeline" and (
        config["chronos_config"].get("tokenizer_class")
        != "MeanScaleUniformBins"
        or config["chronos_config"].get("model_type") != "seq2seq"
    ):
        raise ValueError("Expected the built-in Chronos-T5 tokenizer.")
    return family


def dependencies() -> tuple[Any, Any]:
    """Defers heavy imports until the first forecast."""
    try:
        provider = importlib.import_module("chronos")
        torch = importlib.import_module("torch")
    except ImportError as error:
        raise ImportError(
            'Install "falak-ml[chronos]" to use Chronos.'
        ) from error
    return provider, torch


def _check_package(provider: Any, family: str) -> None:
    """Explains a package that is older than the checkpoint's family."""
    found = getattr(provider, "__version__", "unknown")
    if family == "Chronos3Pipeline" and re.match(r"[0-2]\.", found):
        raise ImportError(
            "Chronos-3 needs chronos-forecasting 3.0.0 or newer, but "
            f"{found} is installed. Install 'falak-ml[chronos]' to update it."
        )


def half_precision(torch: Any, device: str) -> bool:
    """Returns whether the hardware runs 16-bit weights without emulation."""
    if device == "cuda":
        return torch.cuda.is_bf16_supported()
    supported = getattr(torch.cpu, "_is_avx512_bf16_supported", None)
    return supported is not None and supported()


def load(
    provider: Any,
    checkpoint: str | pathlib.Path,
    revision: str | None,
    device: str,
    **options: Any,
) -> tuple[str, Any]:
    """Downloads only configuration and safe weights before local inference."""
    if isinstance(checkpoint, pathlib.Path):
        folder = checkpoint.resolve()
    else:
        hub = importlib.import_module("huggingface_hub")
        folder = pathlib.Path(
            hub.snapshot_download(
                repo_id=checkpoint,
                revision=revision,
                allow_patterns=list(_FILES),
                token=False,
            )
        )
    family = inspect_checkpoint(folder)
    _check_package(provider, family)
    pipeline = provider.BaseChronosPipeline.from_pretrained(
        folder,
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
        device_map=device,
        **options,
    )
    return family, pipeline
