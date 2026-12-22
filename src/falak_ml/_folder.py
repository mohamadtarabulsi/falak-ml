# SPDX-License-Identifier: SUL-1.0
"""Writes the files of one report into a new folder."""

from collections import abc
import contextlib
import os
import pathlib

import pandas as pd

from falak_ml import _output


def check(folder: str | os.PathLike) -> pathlib.Path:
    """Stops before any work if the folder already exists."""
    path = pathlib.Path(folder)
    if os.path.lexists(path):
        raise FileExistsError(f"Output already exists: {path}")
    return path


def write(
    folder: str | os.PathLike, files: abc.Mapping[str, str | pd.DataFrame]
) -> None:
    """Creates a folder with all files, or nothing if one can't be written.

    Args:
        folder: New folder in an existing one.
        files: Text or table for each file name. Tables are written as CSV.
    """
    path = check(folder)
    path.mkdir()
    try:
        with _output.create_many(*(path / name for name in files)) as pending:
            for target, content in zip(pending, files.values(), strict=True):
                if isinstance(content, str):
                    target.write_text(content + "\n", encoding="utf-8")
                else:
                    content.to_csv(target, index=False)
    except BaseException:
        # A failed write leaves the folder empty, so only that is removed.
        with contextlib.suppress(OSError):
            path.rmdir()
        raise
