# SPDX-License-Identifier: SUL-1.0
"""Compare two independent package builds of the committed tree."""

from __future__ import annotations

import gzip
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile


def _source(source: Path, target: Path, epoch: int) -> None:
    """Remove host ownership, timestamps and filesystem iteration order."""
    with (
        tarfile.open(source, "r:gz") as original,
        target.open("wb") as output,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=output, mtime=epoch
        ) as stream,
        tarfile.open(fileobj=stream, mode="w") as archive,
    ):
        for member in sorted(original, key=lambda item: item.name):
            member.mtime = epoch
            member.uid = member.gid = 0
            member.uname = member.gname = ""
            member.pax_headers = {}
            member.mode = 0o755 if member.isdir() else 0o644
            archive.addfile(
                member,
                original.extractfile(member) if member.isfile() else None,
            )


def _wheel(source: Path, target: Path, epoch: int) -> None:
    """Store unchanged entries in a stable order, independent of zlib."""
    with (
        zipfile.ZipFile(source) as original,
        zipfile.ZipFile(target, "w") as archive,
    ):
        for name in sorted(original.namelist()):
            entry = zipfile.ZipInfo(name, time.gmtime(epoch)[:6])
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, original.read(name))


def _build(tree: bytes, directory: Path, epoch: int) -> dict[str, str]:
    """Use the locked build backend and build the wheel from the sdist."""
    directory.mkdir()
    with tarfile.open(fileobj=io.BytesIO(tree)) as archive:
        archive.extractall(directory, filter="data")
    subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation"],
        cwd=directory,
        check=True,
    )
    results = {}
    for pattern, normalize in (("*.whl", _wheel), ("*.tar.gz", _source)):
        (source,) = (directory / "dist").glob(pattern)
        target = directory / source.name
        normalize(source, target, epoch)
        results[source.name] = hashlib.sha256(target.read_bytes()).hexdigest()
    return results


def main() -> None:
    """Publish only matching artifacts, refusing a stale output directory."""
    output = Path("dist")
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Use a clean checkout with an empty dist directory.")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    tree = subprocess.check_output(["git", "archive", revision])
    epoch = int(
        subprocess.check_output(["git", "log", "-1", "--format=%ct", revision])
    )
    os.environ["SOURCE_DATE_EPOCH"] = str(epoch)
    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        first = _build(tree, root / "first", epoch)
        if first != _build(tree, root / "second", epoch):
            raise SystemExit("Independent builds disagree.")
        output.mkdir(exist_ok=True)
        for name, digest in first.items():
            shutil.copyfile(root / "first" / name, output / name)
            print(f"{digest}  {name}")


if __name__ == "__main__":
    main()
