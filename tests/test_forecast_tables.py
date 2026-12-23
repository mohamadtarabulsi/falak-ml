# SPDX-License-Identifier: SUL-1.0
"""Reads workbooks, JSON, compressed text and cloud storage."""

import functools
import gzip
from http import server
import json
import sys
import threading

import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _remote
from falak_ml.forecast import _tables


def _frame():
    """Returns text IDs that type inference would change."""
    return pd.DataFrame(
        {
            "unique_id": ["001"] * 6 + ["NA"] * 6,
            "ds": [*pd.date_range("2025-01-01", periods=6)] * 2,
            "y": [float(value) for value in range(12)],
        }
    )


def _check(source, **options):
    """Compares the forecast from a file with the one from memory."""
    models = {"last": forecast.model("naive")}
    expected = forecast.predict(_frame(), models, horizon=2)
    data = forecast.read_data(source, **options)
    assert data["unique_id"].tolist() == _frame()["unique_id"].tolist()
    pd.testing.assert_frame_equal(
        forecast.predict(data, models, horizon=2), expected
    )


def test_text_formats(tmp_path):
    """JSON and delimited files give the same forecast, compressed or not."""
    frame = _frame().assign(ds=lambda data: data["ds"].astype(str))
    files = {
        "a.json": frame.to_json(orient="records"),
        "columns.json": json.dumps(frame.to_dict(orient="list")),
        "a.jsonl": frame.to_json(orient="records", lines=True) + "\n\n",
        "a.tsv": frame.to_csv(index=False, sep="\t"),
        "a.csv": frame.to_csv(index=False),
    }
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
        _check(tmp_path / name)
        with gzip.open(tmp_path / f"{name}.gz", "wt") as stream:
            stream.write(text)
        _check(str(tmp_path / f"{name}.gz"))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[1, 2]", "list of records"),
        ('{"y": 1}', "list of records"),
        ('{"y": [1], "ds": []}', "equal length"),
        ('[{"y": 1, "y": 2}]', "distinct names"),
        ("[{", "Invalid JSON"),
    ],
)
def test_malformed_json(tmp_path, text, message):
    """Errors name the problem before any forecast starts."""
    path = tmp_path / "bad.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        forecast.read_data(path)


def test_workbook(tmp_path):
    """A sheet can be chosen by name and text cells stay text."""
    pytest.importorskip("openpyxl")
    path = tmp_path / "sales.xlsx"
    with pd.ExcelWriter(path) as book:
        pd.DataFrame({"note": ["unused"]}).to_excel(book, sheet_name="About")
        _frame().to_excel(book, sheet_name="Sales", index=False)
    _check(path, sheet="Sales")
    _check(path, sheet=1)
    assert "note" in forecast.read_data(path)


def test_workbook_cells_keep_their_types(tmp_path):
    """Numbers are ready to use, codes stay text, and 3 is never 3.0."""
    pytest.importorskip("openpyxl")
    path = tmp_path / "sales.xlsx"
    frame = _frame().assign(code="007", price=2.5, sold=[*range(11), None])
    frame.to_excel(path, index=False)
    table = forecast.read_data(path)
    pd.testing.assert_frame_equal(table, frame, check_dtype=False)
    text = str(pd.Series([""]).dtype)  # It is object in pandas 2.
    kinds = table.dtypes.astype(str)
    assert kinds.pop("ds").startswith("datetime64[")
    assert kinds.to_dict() == {
        "unique_id": text,
        "y": "int64",
        "code": text,
        "price": "float64",
        "sold": "object",
    }
    assert [str(value) for value in table["sold"][-2:]] == ["10", "nan"]


def test_workbook_names_are_text(tmp_path):
    """Years and dates in the first row name columns, as in a CSV file."""
    pytest.importorskip("openpyxl")
    path = tmp_path / "wide.xlsx"
    names = ["Product", 2024, pd.Timestamp("2025-01-01")]
    pd.DataFrame([["Tea", 1, 2]], columns=names).to_excel(path, index=False)
    found = list(forecast.read_data(path))
    assert found == ["Product", "2024", "2025-01-01 00:00:00"]


class _Site(server.SimpleHTTPRequestHandler):
    """Serves a folder quietly, and stops halfway through one file."""

    def log_message(self, *_):  # pylint: disable=arguments-differ
        """Prints nothing."""

    def do_GET(self):
        """Promises more of cut.csv than it sends."""
        if self.path != "/cut.csv":
            super().do_GET()
            return
        self.send_response(200)
        self.send_header("Content-Length", "1000")
        self.end_headers()
        self.wfile.write(b"unique_id,ds,y\na,2025-01-01,1\n")


@pytest.fixture(name="site")
def fixture_site(tmp_path, monkeypatch):
    """Serves the files of tmp_path, without the cloud extra installed."""
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setitem(sys.modules, "fsspec", None)
    handler = functools.partial(_Site, directory=tmp_path)
    with server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as web:
        threading.Thread(target=web.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{web.server_port}"
        web.shutdown()


def test_web_addresses(tmp_path, site):
    """A plain address needs no extra and keeps the suffix of the file."""
    _frame().to_csv(tmp_path / "sales.csv.gz", index=False)
    _check(f"{site}/sales.csv.gz")
    _check(f"{site.upper()}/sales.csv.gz?raw=true#top")
    _frame().to_csv(tmp_path / "Umsätze 2025.csv", index=False)
    _check(f"{site}/Umsätze 2025.csv")
    _check(f"{site}/Ums%C3%A4tze%202025.csv")
    forecast.save_object({"a": 1}, tmp_path / "any.falak")
    copy = forecast.load_object(f"{site}/any.falak", trusted=True)
    assert copy == {"a": 1}
    # Nothing can be saved there, so this still asks for a storage driver.
    with pytest.raises(ImportError, match=r"falak-ml\[cloud\]"):
        forecast.save_object({"a": 1}, f"{site}/new.falak")


@pytest.mark.parametrize(
    ("name", "reason"),
    [("lost.csv", ".*404.*"), ("cut.csv", "the last 970 bytes are missing")],
)
def test_a_failed_download_says_why(site, name, reason):
    """Half a file must not pass for all of it."""
    with pytest.raises(
        OSError, match=f"download http.*/{name}: {reason}.*save"
    ):
        forecast.read_data(f"{site}/{name}")


def test_cloud_paths():
    """Archives, object files and tables work with storage URLs."""
    storage = pytest.importorskip("fsspec").filesystem("memory")
    with storage.open("/bucket/sales.csv", "w") as stream:
        _frame().to_csv(stream, index=False)
    url = "memory://bucket/sales.csv"
    _check(url)
    models = {"last": forecast.model("naive")}
    predictor = forecast.Predictor(2).fit(url, models, windows=1)
    predictor.save("memory://bucket/model.zip", data_only=True)
    restored = forecast.Predictor.load(path="memory://bucket/model.zip")
    pd.testing.assert_frame_equal(restored.predict(), predictor.predict())
    forecast.save_object({"a": 1}, "memory://bucket/any.falak")
    copy = forecast.load_object("memory://bucket/any.falak", trusted=True)
    assert copy == {"a": 1}


def test_failed_save_uploads_nothing(monkeypatch):
    """An interrupted save leaves the stored file as it was."""
    storage = pytest.importorskip("fsspec").filesystem("memory")
    with pytest.raises(RuntimeError, match="stop"):
        with _remote.writing("memory://bucket/partial.zip") as path:
            path.write_bytes(b"half")
            raise RuntimeError("stop")
    assert not storage.exists("/bucket/partial.zip")
    monkeypatch.setitem(sys.modules, "fsspec", None)
    with pytest.raises(ImportError, match=r"falak-ml\[cloud\]"):
        forecast.read_data("s3://bucket/sales.csv")


def test_polars_sources(tmp_path):
    """The lazy engine reads the same formats."""
    polars = pytest.importorskip("polars")
    pytest.importorskip("pyarrow")
    module = pytest.importorskip("falak_ml.forecast.polars_source")
    frame = _frame().assign(ds=lambda data: data["ds"].astype(str))
    frame.to_json(tmp_path / "a.jsonl", orient="records", lines=True)
    frame.to_json(tmp_path / "a.json", orient="records")
    polars.from_pandas(frame).write_ipc(tmp_path / "a.arrow")
    for name in ("a.jsonl", "a.json", "a.arrow"):
        table = module.load(tmp_path / name)
        assert table["unique_id"].to_list() == frame["unique_id"].tolist()
    with pytest.raises(ValueError, match="Unknown table format"):
        module.load(tmp_path / "a.txt")
    blocks = polars.concat([polars.from_pandas(frame)] * 3, rechunk=False)
    assert blocks.n_chunks() == 3
    table = module.load(blocks)
    assert table.equals(blocks) and table.n_chunks() == 1


@pytest.mark.parametrize("older", [False, True])
def test_arrow_file_names_are_no_patterns(monkeypatch, tmp_path, older):
    """Polars 1.21 can't turn off patterns when it scans an Arrow file."""
    polars = pytest.importorskip("polars")
    module = pytest.importorskip("falak_ml.forecast.polars_source")
    frame = polars.DataFrame({"unique_id": ["a"], "ds": [1], "y": [2.0]})
    path = tmp_path / "sales[1].arrow"
    frame.write_ipc(path)
    if older:
        monkeypatch.setattr(polars, "scan_ipc", lambda source: source)
    assert module.load(path).equals(frame)


def test_missing_backend(monkeypatch):
    """The message names the extra that installs the reader."""
    monkeypatch.setitem(sys.modules, "openpyxl", None)
    with pytest.raises(ImportError, match=r"falak-ml\[excel\]"):
        _tables.library("openpyxl", "excel")


@pytest.mark.parametrize(
    ("text", "encoding"),
    [
        ("Datum;Menge\n01.02.2026;12,5\n02.02.2026;7\n", "utf-8"),
        ("Datum\tMenge\n01.02.2026\t12,5\n02.02.2026\t7\n", "utf-16"),
        ('Datum,Menge\n01.02.2026,"12,5"\n02.02.2026,7\n\n', "utf-8-sig"),
        ("Datum|Menge\n01.02.2026|12,5\n02.02.2026|7\n", "utf-8"),
    ],
)
def test_files_of_other_programs(tmp_path, text, encoding):
    """Finds the separator and the encoding that Excel and others write."""
    path = tmp_path / "sales.csv"
    path.write_text(text, encoding=encoding)
    expected = pd.DataFrame(
        {"Datum": ["01.02.2026", "02.02.2026"], "Menge": ["12,5", "7"]}
    )
    pd.testing.assert_frame_equal(forecast.read_data(path), expected)


def test_windows_letters_are_read_with_a_warning(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text("Laden;Menge\nCafé;3\n", encoding="cp1252")
    with pytest.warns(UserWarning, match="sales.csv is not in UTF-8"):
        frame = forecast.read_data(path)
    assert frame["Laden"].tolist() == ["Café"]


def test_uneven_rows_still_name_the_line(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text("day,units\n2026-01-01,3\n2026-01-02\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Wrong field count on line 3"):
        forecast.read_data(path)
