# SPDX-License-Identifier: SUL-1.0
"""Store any fitted object, including models from your own code.

Archives hold numbers and settings whenever Falak knows how to rebuild a
model from them. Everything else goes into an object file, which can run code
when it is opened and therefore loads only with trusted=True.
"""

from collections import abc
import contextlib
import errno
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import pickle
import platform
import struct
import sys
import tempfile
from typing import Any
import warnings

import cloudpickle
import pandas as pd

from falak_ml.forecast import _limits
from falak_ml.forecast._remote import reads, writes

_MAGIC = b"FALAKOBJ"
_HEADER = struct.Struct("<8sI")
_MAX_METADATA = 1 << 20
_PACKAGES = (
    "falak-ml numpy pandas scikit-learn lightgbm xgboost catboost "
    "torch polars"
).split()
_MODULES = {"falak-ml": "falak_ml", "scikit-learn": "sklearn"}


def _python() -> str:
    """Returns the version that fixes the layout of compiled functions."""
    return ".".join(platform.python_version_tuple()[:2])


def _version(name: str, module: Any) -> str:
    """Reads a version, also from a renamed build such as xgboost-cpu."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return str(getattr(module, "__version__", "unknown"))


def _versions() -> dict[str, str]:
    """Lists the imported libraries that a saved model may depend on."""
    modules = {name: _MODULES.get(name, name) for name in _PACKAGES}
    return {
        name: _version(name, sys.modules[module])
        for name, module in modules.items()
        if module in sys.modules
    }


def _require_folder(path: str | Path) -> None:
    """Names the missing folder instead of a temporary file inside it."""
    folder = Path(path).parent
    if not folder.is_dir():
        raise FileNotFoundError(
            errno.ENOENT, "No such folder. Create it before saving", str(folder)
        )


@writes
def save_object(value: Any, path: str | os.PathLike[str]) -> None:
    """Saves any Python object, including your own classes and functions.

    The file holds the complete object and the library versions in use. It
    replaces an existing file only after the object has been written.

    Args:
        value: A fitted model, recipe, result or container of them.
        path: Single file to create or replace in an existing directory.

    Raises:
        TypeError: If Python cannot store part of the object, such as an
            open file or a database connection.
        OSError: If writing or replacing the file fails.
    """
    _require_folder(path)
    try:
        payload = cloudpickle.dumps(value)
    except (AttributeError, pickle.PicklingError) as error:
        raise TypeError(
            f"Cannot save {type(value).__name__}: {error}"
        ) from error
    metadata = json.dumps(
        {
            "type": type(value).__name__,
            "python": _python(),
            "versions": _versions(),
            # Functions from a script or notebook are stored as bytecode.
            "bytecode": b"cloudpickle" in payload,
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    ).encode("ascii")
    path = Path(path)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with stream:
            stream.write(_HEADER.pack(_MAGIC, len(metadata)))
            stream.write(metadata)
            stream.write(payload)
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def _unpack(block: bytes) -> tuple[dict, bytes]:
    """Reads the description without opening the stored object."""
    if len(block) < _HEADER.size:
        raise ValueError("Truncated object file")
    magic, size = _HEADER.unpack_from(block)
    if magic != _MAGIC:
        raise ValueError("Expected a file written by save_object")
    end = _HEADER.size + size
    if size > _MAX_METADATA or end > len(block):
        raise ValueError("Truncated object file")
    metadata, payload = json.loads(block[_HEADER.size : end]), block[end:]
    if hashlib.sha256(payload).hexdigest() != metadata["sha256"]:
        raise ValueError("Object file checksum mismatch")
    return metadata, payload


def _rebuild(payload: bytes) -> Any:
    """Opens a pickle, also one that holds an empty date of pandas 2."""
    try:
        return pickle.loads(payload)
    except AttributeError as error:
        if "nat_unpickle" not in str(error):
            raise
        return pd.read_pickle(io.BytesIO(payload))


def _opened(payload: bytes, kind: str, saved: str) -> Any:
    """Opens a pickle, or says which versions can."""
    advice = f"It opens with the versions that saved it: {saved}."
    try:
        return _rebuild(payload)
    except (AssertionError, NotImplementedError) as error:
        # pandas 2 gets this far with the dates and categories of pandas 3.
        raise ValueError(
            f"Cannot rebuild {kind} with pandas {pd.__version__}. {advice}"
        ) from error
    except (AttributeError, TypeError, ValueError, EOFError) as error:
        raise ValueError(f"Cannot rebuild {kind}: {error}. {advice}") from error
    except ImportError as error:
        if str(error.name).startswith("falak_ml"):
            raise ImportError(
                f"Cannot rebuild {kind}: {error}. It was saved with {saved}. "
                "Open it with that version of falak-ml or a later one.",
                name=error.name,
            ) from error
        if error.name is None:
            # A library is there but has moved. A missing one says so itself.
            error.add_note(advice)
        raise


@reads
def load_object(
    path: str | os.PathLike[str],
    *,
    trusted: bool = False,
    sha256: str | None = None,
) -> Any:
    """Opens a file from save_object, or a model saved with custom code.

    Args:
        path: File to read.
        trusted: Confirms that you trust whoever wrote the file. Opening it
            can run any code its author put inside.
        sha256: Fingerprint from file_sha256. Any other file is refused
            before it is opened.

    Returns:
        A new copy of the saved object.

    Raises:
        ValueError: If trusted is False or the file is damaged, or its
            functions were compiled by another Python version.
        ImportError: If a library or module used by the object is missing.
        OSError: If reading the file fails.
    """
    path = Path(path)
    metadata, payload = _unpack(path.read_bytes())
    kind, python = metadata["type"], metadata["python"]
    if trusted is not True:
        raise ValueError(
            f"{path.name} stores a {kind} with Python objects, which can run "
            "code when opened. Pass trusted=True if you trust its source."
        )
    if metadata["bytecode"] and python != _python():
        raise ValueError(
            f"{path.name} stores functions compiled by Python {python}. "
            f"Open it with that version instead of {_python()}."
        )
    saved = ", ".join(f"{k} {v}" for k, v in metadata["versions"].items())
    return _opened(payload, kind, saved)


@contextlib.contextmanager
def fallback(
    value: Any, path: str | os.PathLike[str], data_only: bool
) -> abc.Iterator[None]:
    """Saves the whole object if the block cannot describe it as data."""
    _require_folder(path)
    try:
        yield
    except (AttributeError, OverflowError, TypeError, ValueError) as error:
        if data_only:
            raise
        if isinstance(error, _limits.TooLarge):
            warnings.warn(
                f"{error}. Saving {Path(path).name} with Python objects "
                "instead, so it only loads with trusted=True. "
                "Pass data_only=True to get an error instead of such a file",
                stacklevel=_limits.depth(),
            )
        save_object(value, path)


def stored(path: str | os.PathLike[str]) -> bool:
    """Checks for an object file without reading its contents."""
    with Path(path).open("rb") as stream:
        return stream.read(len(_MAGIC)) == _MAGIC


def class_name(path: str | os.PathLike[str]) -> str:
    """Returns the class of a stored object without opening the object."""
    return _unpack(Path(path).read_bytes())[0]["type"]


def restored(path: str | os.PathLike[str], kind: Any, trusted: bool) -> Any:
    """Opens an object file that must contain the given type."""
    value = load_object(path, trusted=trusted)
    if not isinstance(value, kind):
        raise ValueError(f"Unexpected saved type {type(value).__name__}")
    return value
