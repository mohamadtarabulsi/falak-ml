# SPDX-License-Identifier: SUL-1.0
"""Check the package boundary and license files in the built distributions."""

from __future__ import annotations

import ast
from email.parser import BytesHeaderParser
from pathlib import Path
import re
import tarfile
import zipfile

_COMPARISONS = {"darts", "u8darts", "mlforecast", "autogluon"}
_LICENSES = (
    "LICENSE",
    "LICENSES/Apache-2.0.txt",
    "THIRD_PARTY_NOTICES.md",
)
_EXAMPLES = (
    "examples/daily.csv",
    "examples/future.csv",
    "examples/observations.csv",
)


def _check_imports(name: str, source: bytes) -> None:
    """Reject imports from the benchmark environment in installed code."""
    for node in ast.walk(ast.parse(source, filename=name)):
        modules = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            modules = [node.module or ""]
        for module in modules:
            if module.split(".")[0] in _COMPARISONS:
                raise ValueError(f"{name}:{node.lineno} imports {module}")


def _check_notices(adapted: set[str], notices: str) -> None:
    """Check that source credits and the list of adaptations agree."""
    credited = set(re.findall(r"`(src/falak_ml/[^`\n]+\.py)`", notices))
    missing = sorted(adapted - credited)
    stale = sorted(credited - adapted)
    if missing or stale:
        raise ValueError(
            f"THIRD_PARTY_NOTICES.md missing {missing}, stale {stale}"
        )


def _check_wheel(path: Path) -> None:
    """Check every extra, Python module and shipped license notice."""
    with zipfile.ZipFile(path) as wheel:
        files = wheel.namelist()
        (metadata,) = [f for f in files if f.endswith(".dist-info/METADATA")]
        headers = BytesHeaderParser().parsebytes(wheel.read(metadata))
        for spec in headers.get_all("Requires-Dist", []):
            package = re.split(r"[^\w.-]", spec.strip(), maxsplit=1)[0]
            if package.lower().split(".")[0] in _COMPARISONS:
                raise ValueError(f"{path} declares {spec}")
        directory = metadata.rsplit("/", 1)[0]
        for name in _LICENSES:
            entry = f"{directory}/licenses/{name}"
            if wheel.read(entry) != Path(name).read_bytes():
                raise ValueError(f"Unexpected contents of {entry}")
        adapted = set()
        for name in files:
            if name.endswith(".py"):
                source = wheel.read(name)
                _check_imports(name, source)
                if re.search(rb"(?im)^# adapted from ", source):
                    adapted.add(f"src/{name}")
        entry = f"{directory}/licenses/THIRD_PARTY_NOTICES.md"
        _check_notices(adapted, wheel.read(entry).decode("utf-8"))


def _check_source(path: Path) -> None:
    """Verify the notices and input files used by the installed-wheel tests."""
    root = path.name.removesuffix(".tar.gz")
    with tarfile.open(path, "r:gz") as source:
        for name in (*_LICENSES, *_EXAMPLES):
            entry = source.extractfile(f"{root}/{name}")
            if entry is None or entry.read() != Path(name).read_bytes():
                raise ValueError(f"Unexpected contents of {name} in {path}")


def main() -> None:
    """Inspect the wheel and source archive produced by python -m build."""
    directory = Path("dist")
    (wheel,) = directory.glob("*.whl")
    (archive,) = directory.glob("*.tar.gz")
    _check_wheel(wheel)
    _check_source(archive)
    print(f"Verified {wheel.name} and {archive.name}")


if __name__ == "__main__":
    main()
