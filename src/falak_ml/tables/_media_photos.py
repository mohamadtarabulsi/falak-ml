# SPDX-License-Identifier: SUL-1.0
"""Opens photos and measures their size, colors and rough outline."""

import io
from typing import Any

import numpy as np

try:
    from PIL import Image
    from PIL import ImageOps
except ImportError:
    Image = None

LOOKS = (
    "width",
    "height",
    "shape",
    "red",
    "green",
    "blue",
    "contrast",
    "color",
    "detail",
    "white",
)
# Longest side kept in memory. Models read at most about 500 pixels.
_MOST_PIXELS = 1024
_OUTLINE = 24


def _needs_pillow() -> None:
    if Image is None:
        raise ImportError("needs: python -m pip install 'falak-ml[images]'")


def stored(picture: Any) -> bytes:
    """Turns a Pillow image or an array into the content of a file."""
    _needs_pillow()
    if isinstance(picture, np.ndarray):
        picture = Image.fromarray(picture)
    stream = io.BytesIO()
    # TIFF keeps every kind of picture and is quick, as it doesn't compress.
    ImageOps.exif_transpose(picture).save(stream, format="TIFF")
    return stream.getvalue()


def _eight_bits(photo: "Image.Image") -> "Image.Image":
    """Scales scientific pictures, whose numbers can exceed 255."""
    if not photo.mode.startswith(("I", "F")):
        return photo
    values = np.asarray(photo, dtype=float)
    low, high = np.nanmin(values), np.nanmax(values)
    scaled = (values - low) / max(high - low, 1e-12) * 255
    return Image.fromarray(np.nan_to_num(scaled).astype(np.uint8))


def _opaque(photo: "Image.Image") -> "Image.Image":
    """Puts pictures with see-through areas on a white background."""
    if "A" in photo.getbands() or "transparency" in photo.info:
        clear = photo.convert("RGBA")
        white = Image.new("RGBA", clear.size, "white")
        photo = Image.alpha_composite(white, clear)
    return photo.convert("RGB")


def _decoded(content: bytes) -> tuple["Image.Image", tuple[int, int]]:
    """Returns an upright photo and its width and height before shrinking."""
    with Image.open(io.BytesIO(content)) as photo:
        width, height = photo.size
        # JPEG files can be decoded at a lower resolution, which is faster.
        photo.draft("RGB", (_MOST_PIXELS, _MOST_PIXELS))
        before = photo.size
        upright = _eight_bits(ImageOps.exif_transpose(photo))
    if upright.size != before:
        width, height = height, width
    upright.thumbnail((_MOST_PIXELS, _MOST_PIXELS))
    return _opaque(upright), (width, height)


def open_photo(content: bytes) -> tuple["Image.Image", tuple[int, int]]:
    """Decodes a photo, turns it upright and puts it on a white background.

    Returns:
        The photo in red, green and blue with sides of at most 1,024 pixels,
        and its original width and height.

    Raises:
        ImportError: Pillow is missing.
        ValueError: The content isn't a photo.
    """
    _needs_pillow()
    try:
        return _decoded(content)
    # A broken file can raise almost anything inside a decoder.
    except Exception as error:
        raise ValueError("isn't a readable photo") from error


def look(photo: "Image.Image", size: tuple[int, int]) -> np.ndarray:
    """Measures the values named in LOOKS."""
    small = np.asarray(photo.resize((64, 64)), dtype=np.float32) / 255
    gray = small.mean(axis=2)
    width, height = size
    edges = np.abs(np.diff(gray, axis=0)).mean()
    edges += np.abs(np.diff(gray, axis=1)).mean()
    measured = [
        width,
        height,
        np.log(width / height),
        *small.mean(axis=(0, 1)),
        gray.std(),
        (small.max(axis=2) - small.min(axis=2)).mean(),
        edges,
        (small.min(axis=2) > 0.95).mean(),
    ]
    return np.array(measured, dtype=np.float32)


def outline(photo: "Image.Image") -> np.ndarray:
    """Describes where a small gray version gets brighter or darker."""
    side = _OUTLINE + 1
    small = photo.convert("L").resize((side, side), Image.Resampling.BICUBIC)
    gray = np.asarray(small, dtype=np.float32)
    steps = np.diff(gray, axis=0)[:, :-1], np.diff(gray, axis=1)[:-1]
    return _unit(np.stack(steps).ravel())


def _unit(rows: np.ndarray) -> np.ndarray:
    """Scales vectors to length 1, leaving empty ones at zero."""
    size = np.linalg.norm(rows, axis=-1, keepdims=True)
    return rows / np.maximum(size, 1e-6)


def distinctive(outlines: np.ndarray) -> np.ndarray:
    """Removes what all photos share, such as the bench of a fixed camera.

    The product of two results is 1 for the same photo. It mostly stays above
    0.95 when a photo is resized, brightened or saved again.
    """
    return _unit(outlines - outlines.mean(axis=0))
