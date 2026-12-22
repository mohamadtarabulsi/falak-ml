# SPDX-License-Identifier: SUL-1.0
"""Makes photos and documents for the tests of media columns."""

import io
import zipfile

import numpy as np
import pandas as pd

from falak_ml import tables


def png(shade: float, seed: int) -> bytes:
    """Draws noise whose left half has the given brightness.

    The whole photo is equally bright for every shade.
    """
    from PIL import Image  # pylint: disable=import-outside-toplevel

    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 80, (24, 24, 3))
    pixels[:, :12] += int(150 * shade)
    pixels[:, 12:] += int(150 * (1 - shade))
    stream = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(stream, format="PNG")
    return stream.getvalue()


def halves(photos: list) -> np.ndarray:
    """Stands in for a pretrained model: brightness of each half, repeated."""
    rows = []
    for photo in photos:
        gray = np.asarray(photo.convert("L"), dtype=float) / 255
        left, right = gray[:, :12].mean(), gray[:, 12:].mean()
        rows.append(np.outer([left, right], np.linspace(-1, 1, 20)).ravel())
    return np.array(rows)


def shop(folder, count: int = 120) -> pd.DataFrame:
    """Makes prices that depend on a photo and a number."""
    rng = np.random.default_rng(3)
    shade, size = rng.uniform(size=count), rng.uniform(size=count)
    names = [f"item {index}.png" for index in range(count)]
    for index, name in enumerate(names):
        (folder / name).write_bytes(png(shade[index], index))
    price = 100 * shade + 20 * size + rng.normal(0, 2, count)
    return pd.DataFrame({"photo": names, "size": size, "price": price})


def settings(folder, **options) -> tables.MediaSettings:
    """Reads photos with the stand-in and texts by their words."""
    chosen = {"images": halves, "text": None, "folder": folder}
    return tables.MediaSettings(**(chosen | options))


def fit(frame, target: str, media: tables.MediaSettings, limit=None, **options):
    """Trains quick models on three folds."""
    model = tables.TablePredictor(target, media=media, **options)
    return model.fit(frame, preset="fast", folds=3, time_limit=limit, n_jobs=1)


def docx(text: str) -> bytes:
    """Writes a Word file with one paragraph per line."""
    space = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(
        f"<w:p><w:r><w:t>{line}</w:t></w:r></w:p>" for line in text.split("\n")
    )
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr(
            "word/document.xml",
            f'<w:document xmlns:w="{space}"><w:body>{body}</w:body>'
            "</w:document>",
        )
    return stream.getvalue()
