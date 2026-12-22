# SPDX-License-Identifier: SUL-1.0
"""Check the navigation of the website and the steps around its generator."""

import importlib.util
import json
from pathlib import Path
import subprocess
import tomllib

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_GITHUB = "https://github.com/mohamadtarabulsi/falak-ml"
_SITE = "https://example.org/docs/"


@pytest.fixture(name="tool")
def _tool():
    """Loads a fresh copy, so a test can point it at another folder."""
    path = _ROOT / "tools" / "docs_site.py"
    spec = importlib.util.spec_from_file_location("docs_site", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(name="project")
def _project() -> dict:
    with (_ROOT / "zensical.toml").open("rb") as settings:
        return tomllib.load(settings)["project"]


def _write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def test_every_page_is_in_the_navigation(tool, project):
    """A guide that no reader can reach fails here until nav lists it."""
    errors = tool.navigation_errors(list(tool.navigation(project["nav"])))
    assert not errors, "\n".join(["Edit zensical.toml:", *errors])


def test_a_beginner_sees_a_short_menu(project):
    """Few entries at the top and in each open group, whatever is added."""

    def groups(entries):
        yield entries
        for entry in entries:
            for value in () if isinstance(entry, str) else entry.values():
                if isinstance(value, list):
                    yield from groups(value)

    assert len(project["nav"]) <= 8
    assert max(map(len, groups(project["nav"]))) <= 20


def test_navigation_errors(tool, tmp_path, monkeypatch):
    monkeypatch.setattr(tool, "_ROOT", tmp_path)
    _write(
        tmp_path,
        {name: "" for name in ("docs/a.md", "docs/api/b.md", "docs/c.html")},
    )
    nested = [{"Start": ["a.md", {"More": ["c.html", "gone.md"]}]}, "a.md"]
    files = list(tool.navigation(nested))
    assert files == ["a.md", "c.html", "gone.md", "a.md"]
    assert tool.navigation_errors(files) == [
        "Add api/b.md to nav.",
        "Remove gone.md from nav.",
        "List a.md once.",
    ]


def test_settings_send_no_requests_elsewhere(project):
    """Both settings would make each reader's browser call another company."""
    assert project["theme"]["font"] is False
    assert "repo_url" not in project


@pytest.mark.parametrize(
    "page, link, expected",
    [
        (
            "docs/a.md",
            "../src/falak_ml/__main__.py#L10-L12",
            f"{_GITHUB}/blob/abc/src/falak_ml/__main__.py#L10-L12",
        ),
        (
            "docs/api/b.md",
            "../../README.md#quickstart",
            f"{_GITHUB}/blob/abc/README.md#quickstart",
        ),
        ("docs/a.md", "../examples", f"{_GITHUB}/tree/abc/examples"),
        # From docs/api this is docs/README.md, which the website has.
        ("docs/api/b.md", "../README.md", "../README.md"),
        ("docs/a.md", "b.md#title", "b.md#title"),
        ("docs/a.md", "https://example.org/../x", "https://example.org/../x"),
    ],
)
def test_links_that_leave_docs(tool, page, link, expected):
    text = f"See [one]({link}), [`two`]({link})."
    result = tool.link_outside_files(text, _ROOT / page, "abc")
    assert result == f"See [one]({expected}), [`two`]({expected})."


def test_search_prefers_the_navigation(tool):
    """A beginner page wins a tie and is found by both of its titles."""
    index = {
        "items": [
            {"location": "", "title": "Docs", "path": ["Home"], "text": ""},
            {
                "location": "bounded/",
                "title": "Forecast sales within capacity",
                "path": ["Models", "Forecast sales within capacity"],
                "text": "Seats.",
            },
            {
                "location": "easy/",
                "title": "One command",
                "path": ["Start", "Forecast sales"],
                "text": "Run it.",
            },
            {
                "location": "easy/#install",
                "title": "Install",
                "path": ["Start", "Forecast sales"],
                "text": "pip",
            },
        ]
    }
    tool.rank_by_navigation(index, ["README.md", "easy.md", "bounded.md"])
    assert [(i["title"], i["text"]) for i in index["items"]] == [
        ("Home", "<p>Docs.</p> "),
        ("Forecast sales", "<p>One command.</p> Run it."),
        ("Install", "pip"),
        ("Forecast sales within capacity", "Seats."),
    ]


def test_outside_loads(tool, tmp_path):
    """Only what a browser opens by itself counts, not a link to follow."""
    _write(
        tmp_path,
        {
            "good/index.html": (
                f"<link rel='canonical' href='{_SITE}good/'>"
                "<script src='../a.js'></script><img src='data:image/png,x'>"
                "<a href='https://other.org/'>Read more</a>"
            ),
            "bad/index.html": (
                "<link rel='preconnect' href='https://fonts.example'>"
                "<script src='//cdn.example/x.js'></script>"
                "<img src='http://img.example/x.png'>"
            ),
            "style.css": (
                "@import url('https://css.example/a.css');"
                "@font-face{src:url(//font.example/b.woff2)}"
                "i{background:url(\"data:image/svg+xml,<svg a='http://w3'>\")}"
            ),
        },
    )
    assert list(tool.outside_loads(tmp_path, _SITE)) == [
        "bad/index.html loads https://fonts.example",
        "bad/index.html loads //cdn.example/x.js",
        "bad/index.html loads http://img.example/x.png",
        "style.css loads https://css.example/a.css",
        "style.css loads //font.example/b.woff2",
    ]


def _repository(root: Path, page: str) -> None:
    """Makes a small project with the settings of the real website."""
    text = (_ROOT / "zensical.toml").read_text(encoding="utf-8")
    settings = text[: text.index("nav = [")]
    nav = 'nav = [{ "Home" = "README.md" }, { "Forecast sales" = "easy.md" }]\n'
    _write(
        root,
        {
            "zensical.toml": settings + nav,
            "CHANGELOG.md": "# Changes\n",
            "docs/README.md": "# Docs\n\n## Fit & use\n\n[Easy](easy.md)\n",
            "docs/easy.md": page,
            "docs/logo.svg": "<svg xmlns='http://www.w3.org/2000/svg'/>",
            "docs/favicon.svg": "<svg xmlns='http://www.w3.org/2000/svg'/>",
            "docs/site.css": "",
        },
    )
    git = ["git", "-c", "user.name=a", "-c", "user.email=a@example.org"]
    for command in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m0"]):
        subprocess.run([*git, *command], cwd=root, check=True)


@pytest.mark.parametrize(
    "link, broken",
    [
        # GitHub writes this anchor with two hyphens.
        ("README.md#fit--use", False),
        ("../CHANGELOG.md", False),
        ("README.md#fit-use", True),
        ("missing.md", True),
    ],
)
def test_strict_build(tool, tmp_path, monkeypatch, link, broken):
    pytest.importorskip("zensical")
    pytest.importorskip("latex2mathml")
    monkeypatch.setattr(tool, "_ROOT", tmp_path)
    _repository(tmp_path, f"# One command\n\n[x]({link}) from $4 to $\\phi$.\n")
    if broken:
        with pytest.raises(subprocess.CalledProcessError):
            tool.main()
        return
    tool.main()
    site = tmp_path / "build/docs/site"
    page = (site / "easy/index.html").read_text(encoding="utf-8")
    assert "from $4 to <math" in page and "<mi>&#x003D5;</mi>" in page
    if link.startswith(".."):
        assert f'href="{_GITHUB}/blob/' in page
    index = json.loads((site / "search.json").read_text(encoding="utf-8"))
    assert [item["title"] for item in index["items"]] == [
        "Home",
        "Fit &amp; use",
        "Forecast sales",
    ]
