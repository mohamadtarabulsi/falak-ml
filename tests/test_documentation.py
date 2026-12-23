# SPDX-License-Identifier: SUL-1.0
"""Keep the model catalog and forecasting reference in sync with the package."""

import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from urllib.parse import unquote, urlsplit

_ROOT = Path(__file__).resolve().parents[1]
_PROJECT = "https://github.com/mohamadtarabulsi/falak-ml/"
_RAW = "https://raw.githubusercontent.com/mohamadtarabulsi/falak-ml/main/"


def test_forecast_reference() -> None:
    """Check the same generated pages contributors see in a local checkout."""
    # Line links need the checked-out source even if a wheel is installed.
    subprocess.run(
        [sys.executable, "tools/forecast_reference.py", "--check"],
        cwd=_ROOT,
        env={**os.environ, "PYTHONPATH": str(_ROOT / "src")},
        check=True,
    )


def _destination(page: Path, link: str) -> tuple[Path, str] | None:
    """Resolves local links and GitHub source URLs against this checkout."""
    base = page.parent
    for prefix in (_PROJECT + "blob/main/", _PROJECT + "tree/main/", _RAW):
        if link.startswith(prefix):
            base, link = _ROOT, link[len(prefix) :]
            break
    url = urlsplit(link)
    if url.scheme or url.netloc:
        return None
    path = (base / unquote(url.path)).resolve() if url.path else page
    return path, unquote(url.fragment)


def _valid_anchor(path: Path, fragment: str) -> bool:
    """Checks source line links and Markdown heading links."""
    if not fragment:
        return True
    text = path.read_text(encoding="utf-8")
    if match := re.fullmatch(r"L(\d+)(?:-L(\d+))?", fragment):
        end = int(match[2] or match[1])
        return 1 <= int(match[1]) <= end <= len(text.splitlines())
    for title in re.findall(r"^#{1,6} (.+)$", text, re.MULTILINE):
        slug = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
        if slug == fragment:
            return True
    return False


def test_documentation_links() -> None:
    """Keeps local README, guide and API links navigable on GitHub."""
    pages = [_ROOT / "README.md", *(_ROOT / "docs").rglob("*.md")]
    broken = []
    for page in pages:
        text = page.read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^ )\n]+)\)", text):
            destination = _destination(page, link)
            if destination is None:
                continue
            path, fragment = destination
            if not path.exists() or not _valid_anchor(path, fragment):
                broken.append(f"{page.name} -> {link}")
    assert not broken, "\n".join(broken)


def test_installation_extras() -> None:
    """Check optional dependency names in commands and in sentences."""
    with (_ROOT / "pyproject.toml").open("rb") as metadata:
        extras = tomllib.load(metadata)["project"]["optional-dependencies"]
    pages = [_ROOT / "README.md", *(_ROOT / "docs").rglob("*.md")]
    for page in pages:
        examples = page.read_text(encoding="utf-8")
        for match in re.finditer(
            r"(?<![\w-])(?:\.|falak-ml)\[([\w,-]+)\]|`([\w-]+)`\s+extra\b",
            examples,
        ):
            names = match[1] or match[2]
            missing = set(names.split(",")).difference(extras)
            assert not missing, f"{page.name} lists unknown extras {missing}"
    guide = (_ROOT / "docs" / "install.md").read_text(encoding="utf-8")
    table = guide.partition("## Choose extras")[2]
    for extra in set(extras).difference(("audit", "test", "train")):
        assert f"`{extra}`" in table, f"install.md doesn't mention {extra}"


def test_guides_install_this_version() -> None:
    """A guide that pins another version fails here at the next release."""
    with (_ROOT / "pyproject.toml").open("rb") as metadata:
        version = tomllib.load(metadata)["project"]["version"]
    pages = [_ROOT / "README.md", *(_ROOT / "docs").rglob("*.md")]
    pin = r"(?:falak-ml(?:\[[\w,-]+\])?==|gh release download v)([\w.]+)"
    pinned = [
        (page.name, found)
        for page in pages
        for found in re.findall(pin, page.read_text(encoding="utf-8"))
    ]
    assert len(pinned) >= 3
    assert [x for x in pinned if x[1] != version] == []


def test_install_guide_is_what_runs_on_windows_and_macos() -> None:
    """The commands a beginner copies are the ones the weekly run tries."""
    guide = (_ROOT / "docs" / "install.md").read_text(encoding="utf-8")
    workflow = _ROOT / ".github" / "workflows" / "platforms.yml"
    steps = workflow.read_text(encoding="utf-8")
    for command in (
        'uv tool install --python 3.14 "falak-ml[forecast,excel]"',
        "uv tool update-shell",
        'falak-ml auto daily.csv --horizon "1 week"',
    ):
        assert command in guide
        command = command.replace("falak-ml[", ".[")
        assert f"run: {command}\n" in steps
    example = _ROOT / "examples" / "first_forecast.py"
    code = guide.partition("```python\n")[2].partition("```")[0]
    assert example.read_text(encoding="utf-8").endswith(f'"""\n\n{code}')
