# SPDX-License-Identifier: SUL-1.0
"""Exercise publication and rollback of related output files."""

import os
import pathlib
from unittest import mock

import pytest

from falak_ml import _output


def test_publish_after_writes(tmp_path: pathlib.Path) -> None:
    """Make both files visible only after their writers finish."""
    first = tmp_path / "predictions.csv"
    second = tmp_path / "model.joblib"
    with _output.create_many(first, second) as (csv_file, model):
        csv_file.write_bytes(b"predictions")
        model.write_bytes(b"model")
        assert not first.exists()
        assert not second.exists()
    assert first.read_bytes() == b"predictions"
    assert second.read_bytes() == b"model"
    assert set(tmp_path.iterdir()) == {first, second}


def test_identical_destinations(tmp_path: pathlib.Path) -> None:
    """Roll back when both outputs refer to the same file."""
    path = tmp_path / "result"
    with pytest.raises(FileExistsError):
        with _output.create_many(path, path) as (first, second):
            first.write_bytes(b"first")
            second.write_bytes(b"second")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("kind", ["file", "symlink", "dangling"])
def test_existing_destination(tmp_path: pathlib.Path, kind: str) -> None:
    """Detect existing entries before entering the writing context.

    Args:
        tmp_path: Directory for the destinations and optional link target.
        kind: Type of directory entry at the second destination.
    """
    first = tmp_path / "first"
    second = tmp_path / "second"
    target = tmp_path / "target"
    if kind == "file":
        second.write_bytes(b"original")
    else:
        if kind == "symlink":
            target.write_bytes(b"original")
        try:
            second.symlink_to(target)
        except OSError:
            pytest.skip("Windows allows links only in developer mode.")
    existing = set(tmp_path.iterdir())
    with pytest.raises(FileExistsError, match="second"):
        with _output.create_many(first, second):
            pytest.fail("The existing destination should prevent staging.")
    assert set(tmp_path.iterdir()) == existing
    if kind != "file":
        # Windows adds a prefix for long paths to the target.
        assert str(second.readlink()).endswith(str(target))
    if kind != "dangling":
        assert second.read_bytes() == b"original"


def test_write_failure(tmp_path: pathlib.Path) -> None:
    """Discard complete and partial files if the writer raises."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    with pytest.raises(OSError, match="write failed"):
        with _output.create_many(first, second) as (left, right):
            left.write_bytes(b"complete")
            right.write_bytes(b"partial")
            raise OSError("write failed")
    assert not list(tmp_path.iterdir())


def test_missing_staged_file(tmp_path: pathlib.Path) -> None:
    """Roll back the first file if the second writer never creates its file."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    with pytest.raises(FileNotFoundError):
        with _output.create_many(first, second) as (left, _):
            left.write_bytes(b"complete")
    assert not list(tmp_path.iterdir())


def test_competing_writer(tmp_path: pathlib.Path) -> None:
    """Preserve a second destination created while staging both outputs."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    with pytest.raises(FileExistsError):
        with _output.create_many(first, second) as (left, right):
            left.write_bytes(b"first")
            right.write_bytes(b"second")
            second.write_bytes(b"winner")
    assert list(tmp_path.iterdir()) == [second]
    assert second.read_bytes() == b"winner"


def test_preserve_replaced_file(tmp_path: pathlib.Path) -> None:
    """Protect another writer's file if it replaces the first published link.

    Args:
        tmp_path: Directory shared by both writers.
    """
    first = tmp_path / "first"
    second = tmp_path / "second"
    link = os.link

    def compete(source: pathlib.Path, destination: pathlib.Path) -> None:
        # Interleave the writers deterministically between the two link calls.
        if destination == second:
            first.unlink()
            first.write_bytes(b"replacement")
            second.write_bytes(b"winner")
        link(source, destination)

    with mock.patch.object(os, "link", side_effect=compete):
        with pytest.raises(FileExistsError):
            with _output.create_many(first, second) as (left, right):
                left.write_bytes(b"first")
                right.write_bytes(b"second")
    assert set(tmp_path.iterdir()) == {first, second}
    assert first.read_bytes() == b"replacement"
    assert second.read_bytes() == b"winner"
