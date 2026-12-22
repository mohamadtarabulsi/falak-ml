# SPDX-License-Identifier: SUL-1.0
"""Lists the pretrained models that turn photos and texts into numbers."""

from collections import abc
import dataclasses
import os
from typing import Any

import numpy as np
import pandas as pd


@dataclasses.dataclass(frozen=True)
class MediaModel:
    """Weights on the Hugging Face Hub, fixed to one revision.

    Attributes:
        name: Short name to pass to MediaSettings.
        reads: images or text.
        library: Module that runs the model.
        about: What the model is good at.
        repository: Owner and name on the Hub.
        revision: Commit that Falak was tested with.
        license: License of the weights.
        megabytes: Size of the download.
        numbers: Values per photo or passage.
        seconds: Time for 1,000 photos or passages on four processor cores.
        languages: Languages the model was trained on, for text.
        options: Settings for the library that runs the model.
    """

    name: str
    reads: str
    library: str
    about: str
    repository: str
    revision: str
    license: str
    megabytes: int
    numbers: int
    seconds: float
    languages: str = ""
    options: tuple[tuple[str, Any], ...] = ()


_MODELS = (
    MediaModel(
        "mobilenet-small",
        "images",
        "timm",
        "Fastest, for large tables without a GPU",
        "timm/mobilenetv4_conv_small.e2400_r224_in1k",
        "331fb803779522b685cf942e15f914fb6741c1eb",
        "Apache-2.0",
        15,
        1280,
        11,
    ),
    MediaModel(
        "dinov2-small",
        "images",
        "timm",
        "Shapes, textures and fine detail",
        "timm/vit_small_patch14_reg4_dinov2.lvd142m",
        "c04b5193082a8d5b0c4856c7937384a48136c5de",
        "Apache-2.0",
        88,
        384,
        56,
        options=(("img_size", 224),),
    ),
    MediaModel(
        "siglip2-base",
        "images",
        "timm",
        "What a photo shows, learned from captions",
        "timm/vit_base_patch16_siglip_224.v2_webli",
        "4c3661e5ac879a276ddc5ddc6d3f0ecc78fd5d82",
        "Apache-2.0",
        372,
        768,
        126,
    ),
    MediaModel(
        "potion-small",
        "text",
        "model2vec",
        "Fastest, averages word meanings",
        "minishlab/potion-base-8M",
        "bf8b056651a2c21b8d2565580b8569da283cab23",
        "MIT",
        30,
        256,
        0.2,
        "English",
    ),
    MediaModel(
        "potion-multilingual",
        "text",
        "model2vec",
        "Fastest for other languages, averages word meanings",
        "minishlab/potion-multilingual-128M",
        "73908c3438cf03b6a01bcb9611d62b23d0726f08",
        "MIT",
        512,
        256,
        0.8,
        "101 languages",
    ),
    MediaModel(
        "bge-small",
        "text",
        "sentence_transformers",
        "Reads whole sentences",
        "BAAI/bge-small-en-v1.5",
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "MIT",
        133,
        384,
        66,
        "English",
    ),
    MediaModel(
        "e5-multilingual",
        "text",
        "sentence_transformers",
        "Reads whole sentences in many languages",
        "intfloat/multilingual-e5-small",
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        "MIT",
        471,
        384,
        64,
        "94 languages",
        options=(("prompt", "query: "),),
    ),
    MediaModel(
        "qwen3",
        "text",
        "sentence_transformers",
        "Largest, too slow for most tables without a GPU",
        "Qwen/Qwen3-Embedding-0.6B",
        "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "Apache-2.0",
        1192,
        1024,
        2157,
        "Over 100 languages",
    ),
)
# Used unless the user chooses another model or none.
DEFAULTS = {"images": "siglip2-base", "text": "potion-small"}
# Optional dependencies that install each library.
EXTRAS = {
    "timm": "images",
    "model2vec": "documents",
    "sentence_transformers": "sentences",
}

Reader = abc.Callable[[list], np.ndarray]


@dataclasses.dataclass(frozen=True)
class MediaSettings:
    """How to read the photo, document and text columns of a table.

    Attributes:
        images: Name from media_models, a timm model on the Hugging Face Hub
            such as "timm/resnet18.a1_in1k", or your own function that turns
            a list of Pillow images into one row of numbers each. None
            measures only size and color.
        text: Name from media_models, a sentence-transformers model on the
            Hub, or your own function that turns a list of strings into one
            row of numbers each. None counts words only.
        cache: Folder that keeps the numbers of each file, so that a second
            run skips the slow part. The default folder is deleted when
            Python ends.
        folder: Where relative file names start. The folder of the table and
            the current folder are tried by default.
        only_in: Folders that hold every file that may be opened, for tables
            from people you don't trust. Files elsewhere and hidden files
            count as missing, and files over 50 MB are left out. By default a
            table can name any file.
        allow_urls: Whether to download files that are web addresses. Turn
            it on only for tables whose addresses you trust.
        keep_copies_together: Whether rows that share a photo, a document
            or a text stay on one side of each test.
        most_passages: Passages of about 200 words to read per document.
            Longer documents are sampled evenly.
        scans: Whether docling reads PDF and Word files, which recognizes
            scanned pages and tables but takes seconds per page.
        device: Where models run, such as cpu or cuda. A GPU is used by
            default when there is one.
    """

    images: str | Reader | None = DEFAULTS["images"]
    text: str | Reader | None = DEFAULTS["text"]
    cache: str | os.PathLike | None = None
    folder: str | os.PathLike | None = None
    only_in: abc.Sequence[str | os.PathLike] | None = None
    allow_urls: bool = False
    keep_copies_together: bool = True
    most_passages: int = 16
    scans: bool = False
    device: str | None = None

    def __post_init__(self):
        if self.most_passages < 1:
            raise ValueError("Expected at least one passage per document")
        find(self.images, "images")
        find(self.text, "text")


def find(chosen: str | Reader | None, reads: str) -> MediaModel | None:
    """Returns the model behind a name, or nothing for your own function.

    A Hub name can end in "@" and a revision.
    """
    if chosen is None or callable(chosen):
        return None
    listed = {model.name: model for model in _MODELS if model.reads == reads}
    if chosen in listed:
        return listed[chosen]
    repository, _, revision = str(chosen).partition("@")
    if "/" not in repository:
        raise ValueError(
            f"Unknown model {chosen!r} for {reads}. Use {list(listed)}"
        )
    library = "timm" if reads == "images" else "sentence_transformers"
    return MediaModel(
        chosen,
        reads,
        library,
        "",
        repository,
        revision or "main",
        license="",
        megabytes=0,
        numbers=0,
        seconds=0,
    )


def media_models() -> pd.DataFrame:
    """Lists the models that MediaSettings can use by name.

    All weights allow commercial use and load without running code from the
    download. Seconds are for 1,000 photos or passages of about 200 words on
    four cores of a server processor. Processors that compute with 16-bit
    numbers need as little as a third of that.
    """
    rows = []
    for model in _MODELS:
        row = dataclasses.asdict(model)
        row["default"] = DEFAULTS[model.reads] == model.name
        row["extra"] = EXTRAS[model.library]
        rows.append(row)
    table = pd.DataFrame(rows).drop(columns=["options", "revision", "library"])
    order = ["name", "reads", "about", "extra", "default", "megabytes"]
    return table[[*order, *(name for name in table if name not in order)]]
