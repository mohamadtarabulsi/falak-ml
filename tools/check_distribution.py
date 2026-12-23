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
_SPDX = "# SPDX-License-Identifier: SUL-1.0"
_ACCEPTED = {"Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "MIT"}
# The license of each known source. Darts passes on code by the MIT authors.
_SOURCES = {
    "autogluon": "Apache-2.0",
    "darts": "Apache-2.0",
    "gluonts": "Apache-2.0",
    "granite tsfm": "Apache-2.0",
    "mlforecast": "Apache-2.0",
    "toto": "Apache-2.0",
    "utilsforecast": "Apache-2.0",
    "jan beitner": "MIT",
    "konstantin ditschuneit": "MIT",
    "phil wang": "MIT",
}
_CHANGES = re.compile(r"\b(?:Changes?|Modified)\b")
# A copyright line of anybody else means a source that is not listed above.
_OTHER_OWNER = re.compile(
    r"copyright (\(c\) )?([\d, -]+ )?(?![\d(]|amazon|contributors to the tsfm|"
    r"datadog|fastai|nixtla|unit8|jan beitner|konstantin ditschuneit|phil wang)"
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


def _read_credits(source: str) -> tuple[str, str]:
    """Return all credits, and only their parts before the list of changes."""
    blocks = [
        " ".join(block.replace("\n#", " ").split())
        for block in re.findall(r"(?m)(?:^#.*\n)+", source)
        if "# adapted from " in block.lower()
    ]
    origins = [_CHANGES.split(block)[0] for block in blocks]
    return " ".join(blocks), " ".join(origins)


def _licenses(credit: str, origin: str) -> tuple[set[str], set[str]]:
    """Return the licenses that the sources need, and all that may be named."""
    known = {n for source, n in _SOURCES.items() if source in origin.lower()}
    if credit and (not known or _OTHER_OWNER.search(credit.lower())):
        return known, _ACCEPTED
    return known, known


def _check_license(name: str, line: str, credit: str, origin: str) -> None:
    """Check the first line against the sources that the credit names."""
    known, allowed = _licenses(credit, origin)
    named = {n for n in _ACCEPTED if re.search(rf"\b{n}\b", credit)}
    found = set(line.split(" AND ")) - {_SPDX}
    if known | named <= found <= allowed and (found or not credit):
        return
    if allowed != known:
        accepted = ", ".join(sorted(_ACCEPTED))
        raise ValueError(
            f"{name}: the first line needs the license of each source in the "
            f"credit. Falak accepts {accepted}"
        )
    expected = " AND ".join([_SPDX, *sorted(known)])
    raise ValueError(
        f"{name}: wrong license, expected {expected!r}. A credit starts with "
        "'# Adapted from' and has the copyright line of each source"
    )


def _check_credit(name: str, source: str) -> bool:
    """Check the license line and the credit, and say if there is a credit."""
    credit, origin = _read_credits(source)
    line = source.split("\n", 1)[0].strip()
    _check_license(name, line, credit, origin)
    if credit and credit == origin:
        raise ValueError(f"{name}: add 'Changes: ...' to the credit")
    years = "2018-2019" if "GluonTS" in origin else "2019"
    owner = f"Copyright {years} Amazon.com, Inc."
    if "gluon" in origin.lower() and owner not in credit:
        raise ValueError(f"{name}: expected {owner!r} in the credit")
    return bool(credit)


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
                if _check_credit(name, source.decode("utf-8")):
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
