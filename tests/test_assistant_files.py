# SPDX-License-Identifier: SUL-1.0
"""Files are opened, fetched and saved without harm to anything else."""

import gzip
from http import client
import io
import os
import pathlib
import re
import socket
import sys
from urllib import request
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml.assistant import _download
from falak_ml.assistant import _files
from falak_ml.assistant import _results
from falak_ml.assistant import _sizes
from falak_ml.assistant import access

_LINKS = pytest.mark.skipif(
    os.name == "nt", reason="links need rights on Windows"
)


def test_large_files_are_refused_before_they_are_read(tmp_path, monkeypatch):
    monkeypatch.setattr(_sizes, "MOST_BYTES", 10**6)
    plain, packed = tmp_path / "a.csv", tmp_path / "b.csv.gz"
    plain.write_bytes(b"1\n" * 600_000)
    with gzip.open(packed, "wb") as stream:
        stream.write(b"1\n" * 600_000)
    book = tmp_path / "c.xlsx"
    with zipfile.ZipFile(book, "w", zipfile.ZIP_DEFLATED) as stream:
        stream.writestr("xl/worksheets/sheet1.xml", b"1\n" * 600_000)
    assert packed.stat().st_size < 10**4 and book.stat().st_size < 10**4
    for path in (plain, packed, book):
        with pytest.raises(ValueError, match="holds more than 1 MB"):
            _files.read(str(path))


@pytest.mark.parametrize("ending", ["parquet", "feather"])
def test_too_many_cells_are_refused(ending, tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    monkeypatch.setattr(_sizes, "_MOST_CELLS", 1000)
    path = tmp_path / f"a.{ending}"
    frame = pd.DataFrame({"x": np.zeros(600), "y": 1})
    getattr(frame, f"to_{ending}")(path)
    with pytest.raises(ValueError, match="600 rows with 2 columns"):
        _files.read(str(path))
    getattr(frame[:500], f"to_{ending}")(path)
    assert _files.read(str(path)).shape == (500, 2)


@pytest.mark.parametrize("ending", ["parquet", "feather"])
def test_a_damaged_columnar_file_is_explained(ending, tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / f"a.{ending}"
    getattr(pd.DataFrame({"x": np.zeros(600)}), f"to_{ending}")(path)
    path.write_bytes(path.read_bytes()[:-20])
    with pytest.raises(ValueError, match="damaged or has a password"):
        _files.read(str(path))


def test_one_entry_far_from_the_table_is_named(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    for row in [["Day", "Sold"], *([day, 1] for day in range(2000))]:
        book.active.append(row)
    # An empty cell with a color does no harm.
    book.active["XFD9"].fill = openpyxl.styles.PatternFill("solid", "FF0000")
    path = tmp_path / "sales.xlsx"
    book.save(path)
    assert _files.read(str(path)).shape == (2000, 2)
    book.active["XFA7"] = "x"
    book.save(path)
    with pytest.raises(ValueError, match="2,001 rows .* in cell XFA7"):
        _files.read(str(path))


def test_a_locked_or_damaged_file_is_explained(tmp_path):
    book, packed = tmp_path / "a.xlsx", tmp_path / "b.csv.gz"
    # Excel files with a password start like this.
    book.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" * 100)
    packed.write_bytes(gzip.compress(b"a,b\n1,2\n" * 999)[:-20])
    for path in (book, packed):
        with pytest.raises(ValueError, match="damaged or has a password"):
            _files.read(str(path))


def test_a_file_that_may_not_be_opened_is_explained(tmp_path, monkeypatch):
    """Excel locks an open workbook on Windows, and rights can be missing."""

    def refuse(*_, **__):
        raise PermissionError(13, "Permission denied")

    path = tmp_path / "sales.csv"
    path.write_text("a\n1\n")
    allowed = access.Access([tmp_path])
    with monkeypatch.context() as patch:
        patch.setattr(_files.sources, "read_data", refuse)
        with pytest.raises(ValueError, match="sales.csv can't be opened.*lose"):
            _files.read(allowed.table("sales.csv"))
    # A folder that this user may not enter gives the error earlier.
    monkeypatch.setattr(pathlib.Path, "stat", refuse)
    with pytest.raises(ValueError, match="locked/x.csv can't be opened") as no:
        allowed.table("locked/x.csv")
    assert "outside" not in str(no.value)


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux has the limit")
def test_reading_leaves_half_of_the_memory_to_others(monkeypatch):
    import resource  # pylint: disable=import-outside-toplevel

    def limit():
        return resource.getrlimit(resource.RLIMIT_AS)[0]

    before, ask = limit(), os.sysconf
    # A computer with 200 MB.
    pages = 200 * 2**20 // ask("SC_PAGE_SIZE")
    monkeypatch.setattr(
        os, "sysconf", lambda n: pages if n == "SC_PHYS_PAGES" else ask(n)
    )
    with pytest.raises(MemoryError), _sizes.limited():
        assert len(bytearray(20 * 2**20)) == 20 * 2**20
        bytearray(150 * 2**20)
    assert limit() == before


def _fill(folder):
    folder.mkdir()
    (folder / "report.txt").write_text("new")


def test_a_result_never_replaces_anything(tmp_path):
    said = []

    def note(stage, draft):
        said.append((stage, draft))

    wanted = tmp_path / "run"
    folders = [_files.save(str(wanted), _fill, note) for _ in range(3)]
    assert folders == [str(wanted), f"{wanted}-2", f"{wanted}-3"]
    (tmp_path / "file").write_text("old")
    (tmp_path / "empty").mkdir()
    for name in ("file", "empty"):
        found = _files.save(str(tmp_path / name), _fill, note)
        assert found == str(tmp_path / f"{name}-2")
    assert (tmp_path / "file").read_text() == "old"
    assert not list((tmp_path / "empty").iterdir())
    assert len({draft for _, draft in said}) == 5
    assert {stage for stage, _ in said} == {"Saving the results"}


def test_a_failed_save_leaves_nothing(tmp_path):
    seen = []

    def write(folder):
        _fill(folder)
        seen.extend(path.name for path in tmp_path.iterdir())
        raise OSError("No space left on device")

    with pytest.raises(OSError, match="No space left"):
        _files.save(str(tmp_path / "run"), write, lambda *_, **__: None)
    # Unfinished work is hidden, so nobody takes it for a result.
    assert len(seen) == 1 and re.fullmatch(r"\.falak-ml-\w{16}", seen[0])
    assert not list(tmp_path.iterdir())


@_LINKS
def test_a_link_that_appears_while_a_run_waits_is_refused(tmp_path):
    secret, shop = tmp_path / "secret", tmp_path / "shop"
    secret.mkdir()
    shop.mkdir()
    for name in ("sales.csv", "report.txt"):
        (secret / name).write_text("a\n1\n")
        (shop / name).symlink_to(secret / name)
    (shop / "out").symlink_to(secret)
    with pytest.raises(ValueError, match="was moved or replaced"):
        _files.read(str(shop / "sales.csv"))
    with pytest.raises(ValueError, match="was moved or replaced"):
        files = {"report.txt": str(shop / "report.txt")}
        _results.show(files, "report.txt", None, 0)
    with pytest.raises(ValueError, match="was moved or replaced"):
        _files.save(str(shop / "out" / "run"), _fill, lambda *_, **__: None)
    assert len(list(secret.iterdir())) == 2


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="Windows lacks pipes")
def test_a_pipe_that_takes_the_place_of_a_file_holds_up_nobody(tmp_path):
    """Whoever opens a pipe waits for its other end, maybe forever."""
    for name in ("sales.csv", "report.txt", "settings.json"):
        os.mkfifo(tmp_path / name)
    table, report = (str(tmp_path / n) for n in ("sales.csv", "report.txt"))
    calls = (
        lambda: _files.read(table),
        lambda: _files.sheets(table.replace(".csv", ".xlsx")),
        lambda: _results.show({"report.txt": report}, "report.txt", None, 0),
        lambda: _files.unmoved(str(tmp_path / "settings.json")),
    )
    for call in calls:
        with pytest.raises(ValueError, match="moved or replaced. Start again"):
            call()
    # The folder for a result need not exist yet.
    assert _files.unmoved(str(tmp_path / "new" / "deep"))


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/a.csv",
        "file:///etc/passwd",
        "https://127.0.0.1/a.csv",
        "https://localhost/a.csv",
        "https://10.0.0.1/a.csv",
        "https://169.254.169.254/latest",
        "https://[::1]/a.csv",
        "https://224.0.0.1/a.csv",
        # 127.0.0.1, as networks with new addresses write it.
        "https://[64:ff9b::7f00:1]/a.csv",
        "https://[2002:7f00:1::]/a.csv",
    ],
)
def test_downloads_never_reach_the_local_network(url, tmp_path):
    with pytest.raises(ValueError, match="not a public|not an https"):
        _download.fetch(url, tmp_path, 100)


@pytest.fixture(name="site")
def fixture_site(monkeypatch):
    """A public site without a network. It sends the content to any address."""

    class Opener:
        content = b"a,b\n1,2\n"
        asked = []

        def open(self, url, **_):
            self.asked.append(url)
            return io.BytesIO(self.content)

    def look_up(host, _):
        number = "10.0.0.1" if host == "inside.test" else "93.184.215.14"
        return [(None, None, None, "", (number, 0))]

    monkeypatch.setattr(socket, "getaddrinfo", look_up)
    monkeypatch.setattr(request, "build_opener", lambda *_: Opener())
    return Opener


@pytest.mark.parametrize(
    "path, name",
    [
        ("sales.csv?key=1", "table.csv"),
        ("Sales.JSON.gz", "table.json.gz"),
        ("export", "table.csv"),
        ("virus.exe", "table.csv"),
        # Windows takes such names for paths.
        ("C:\\Users\\me\\budget.xlsx", "table.xlsx"),
        ("..\\..\\..\\budget.xlsx", "table.xlsx"),
        ("%2e%2e%5cbudget.csv", "table.csv"),
    ],
)
def test_an_address_never_names_the_downloaded_file(site, path, name, tmp_path):
    found = _download.fetch(f"https://example.com/{path}", tmp_path, 100)
    assert found == tmp_path / name and found.read_bytes() == site.content


@pytest.mark.parametrize(
    "typed, sent",
    [
        ("my sales.csv", "my%20sales.csv"),
        ("my%20sales.csv?a=b c&d=%C3%A9", "my%20sales.csv?a=b%20c&d=%C3%A9"),
        ("ventes-été.csv", "ventes-%C3%A9t%C3%A9.csv"),
        ("a/b;c=1,2/~me/x(1).csv?k=a+b", "a/b;c=1,2/~me/x(1).csv?k=a+b"),
    ],
)
def test_an_address_is_sent_as_a_browser_does(site, typed, sent, tmp_path):
    _download.fetch(f"https://example.com/{typed}", tmp_path, 100)
    assert site.asked == [f"https://example.com/{sent}"]


@pytest.mark.parametrize(
    "start",
    [b"<!DOCTYPE html><html>", b"\xef\xbb\xbf\n <HTML lang='en'>\n<head>"],
)
@pytest.mark.parametrize("name", ["edit?usp=sharing", "sales.xlsx?dl=0"])
def test_a_web_page_is_not_read_as_a_table(site, start, name):
    site.content = start + b"<body>a,b\n1,2\n</body></html>"
    with pytest.raises(ValueError, match="shows a web page.*download link"):
        _files.read(f"https://example.com/{name}")


@pytest.mark.parametrize(
    "error", [client.InvalidURL("odd port"), TimeoutError("timed out")]
)
def test_a_download_that_fails_says_which(site, monkeypatch, error, tmp_path):
    def fail(*_, **__):
        raise error

    monkeypatch.setattr(site, "open", fail)
    with pytest.raises(ValueError, match="Could not download https://ex"):
        _download.fetch("https://example.com:80/a.csv", tmp_path, 100)


def test_a_download_stops_at_the_limit(site, tmp_path):
    with pytest.raises(ValueError, match="larger than 0 MB"):
        _download.fetch("https://example.com/a.csv", tmp_path, 7)
    assert _files.read("https://example.com/a.csv").shape == (1, 2)
    del site


def test_a_redirect_into_the_local_network_is_refused(site):
    del site
    # pylint: disable-next=protected-access
    follow = _download._Redirect().redirect_request
    first = request.Request("https://example.com/a.csv")
    rest = (io.BytesIO(), 302, "Found", {})
    found = follow(first, *rest, "https://example.org/b.csv")
    assert found.full_url == "https://example.org/b.csv"
    for url in ("https://inside.test/a.csv", "http://example.com/a.csv"):
        with pytest.raises(ValueError, match="not a public|not an https"):
            follow(first, *rest, url)
