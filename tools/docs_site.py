# SPDX-License-Identifier: SUL-1.0
"""Builds the documentation website from docs/ and stops at a broken link.

Install the docs dependency group first. Settings and navigation are in
zensical.toml. For a live preview while writing, run `zensical serve`.
"""

import collections
from collections.abc import Iterator
import html
from html import parser
import importlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
_GITHUB = "https://github.com/mohamadtarabulsi/falak-ml"


def navigation(entries: list[Any]) -> Iterator[str]:
    """Yields the file of each page in the order of the navigation."""
    for entry in entries:
        for value in [entry] if isinstance(entry, str) else entry.values():
            if isinstance(value, str):
                yield value
            else:
                yield from navigation(value)


def navigation_errors(files: list[str]) -> list[str]:
    """Finds pages that no reader can reach and entries that lead nowhere."""
    docs = _ROOT / "docs"
    pages = {path.relative_to(docs).as_posix() for path in docs.rglob("*.md")}
    counts = collections.Counter(files)
    return [
        *(f"Add {page} to nav." for page in sorted(pages.difference(files))),
        *(
            f"Remove {file} from nav."
            for file in files
            if not (docs / file).is_file()
        ),
        *(f"List {file} once." for file in counts if counts[file] > 1),
    ]


def link_outside_files(text: str, page: Path, commit: str) -> str:
    """Points links that leave docs/ at the same file on GitHub.

    The website has only the files in docs/. Naming the commit keeps line
    links such as `../src/falak_ml/__main__.py#L10` right after main moves on.
    """

    def replace(match: re.Match[str]) -> str:
        path, mark, anchor = match[1].partition("#")
        target = (page.parent / path).resolve()
        if target.is_relative_to(_ROOT / "docs"):
            return match[0]
        kind = "tree" if target.is_dir() else "blob"
        name = target.relative_to(_ROOT).as_posix()
        return f"]({_GITHUB}/{kind}/{commit}/{name}{mark}{anchor})"

    return re.sub(r"\]\((\.\./[^ )\n]+)\)", replace, text)


def render_math(page: str) -> str:
    """Turns formulas into MathML, which browsers show without a script."""
    converter = importlib.import_module("latex2mathml.converter")

    def replace(match: re.Match[str]) -> str:
        display = "block" if match[2] == "[" else "inline"
        return converter.convert(html.unescape(match[3]), display=display)

    return re.sub(
        r"<(div|span) class=\"arithmatex\">\\([\[(])(.*?)\\[\])]</\1>",
        replace,
        page,
        flags=re.DOTALL,
    )


def rank_by_navigation(index: dict[str, Any], files: list[str]) -> None:
    """Gives pages in the search index the titles and order of the navigation.

    Search puts matches in a title first and keeps the order of the index for
    equal matches. The navigation starts with the pages for beginners.
    """
    order = {
        file.replace("README.md", "").replace(".md", "/"): position
        for position, file in enumerate(files)
    }
    for item in index["items"]:
        if item["location"] in order:
            heading, title = item["title"], item["path"][-1]
            if heading != title:
                item["title"] = title
                item["text"] = f"<p>{heading}.</p> " + item["text"]
    index["items"].sort(
        key=lambda item: order[item["location"].partition("#")[0]]
    )


class _Loads(parser.HTMLParser):
    """Collects the addresses a browser opens by itself on one page."""

    def __init__(self) -> None:
        super().__init__()
        self.found: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        if tag == "a":
            return
        self.found.extend(
            value
            for name, value in attrs
            if name in {"src", "srcset", "href", "data", "poster"} and value
        )


def outside_loads(site: Path, address: str) -> Iterator[str]:
    """Yields each font, script, style or image that another server sends."""
    outside = re.compile(rf"(?!{re.escape(address)})(?:https?:)?//")
    for path in sorted(site.rglob("*")):
        found: list[str] = []
        if path.suffix == ".html":
            page = _Loads()
            page.feed(path.read_text(encoding="utf-8"))
            found = page.found
        elif path.suffix == ".css":
            style = path.read_text(encoding="utf-8")
            found = re.findall(
                r"(?:@import\s+)?(?:url\(|@import)\s*[\"']?([^\"')\s]+)", style
            )
        for link in found:
            if outside.match(link):
                yield f"{path.relative_to(site).as_posix()} loads {link}"


def _copy_docs(folder: Path) -> None:
    """Copies the pages and settings, with links to GitHub where needed."""
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(_ROOT / "docs", folder / "docs")
    shutil.copy(_ROOT / "zensical.toml", folder)
    command = ["git", "rev-parse", "HEAD"]
    commit = subprocess.check_output(command, cwd=_ROOT, text=True).strip()
    for copy in (folder / "docs").rglob("*.md"):
        page = _ROOT / copy.relative_to(folder)
        text = link_outside_files(page.read_text("utf-8"), page, commit)
        copy.write_text(text, encoding="utf-8")


def _finish(site: Path, files: list[str]) -> None:
    """Renders formulas and orders the search index of a built website."""
    for path in site.rglob("*.html"):
        page = path.read_text(encoding="utf-8")
        if "arithmatex" in page:
            path.write_text(render_math(page), encoding="utf-8")
    search = site / "search.json"
    index = json.loads(search.read_text(encoding="utf-8"))
    rank_by_navigation(index, files)
    search.write_text(json.dumps(index), encoding="utf-8")


def main() -> None:
    """Builds the website in build/docs/site and stops at any problem."""
    settings = tomllib.loads((_ROOT / "zensical.toml").read_text("utf-8"))
    project = settings["project"]
    files = list(navigation(project["nav"]))
    if errors := navigation_errors(files):
        raise SystemExit("\n".join(["Edit zensical.toml:", *errors]))
    folder = _ROOT / "build" / "docs"
    _copy_docs(folder)
    command = [sys.executable, "-m", "zensical", "build", "--strict"]
    subprocess.run(command, cwd=folder, check=True)
    site = folder / "site"
    _finish(site, files)
    if loads := list(outside_loads(site, project["site_url"])):
        raise SystemExit("\n".join(loads))
    print(f"Read it with: {sys.executable} -m http.server -d {site}")


if __name__ == "__main__":
    main()
