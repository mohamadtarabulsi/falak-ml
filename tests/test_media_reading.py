# SPDX-License-Identifier: SUL-1.0
"""Checks how files and texts of a table are found, opened and cut."""

# pylint: disable=protected-access

import io
import sys
import types
import urllib.error

import numpy as np
import pandas as pd
import pytest

from falak_ml.tables import _columns
from falak_ml.tables import _media_cells
from falak_ml.tables import _media_photos
from falak_ml.tables import _media_read
from falak_ml.tables import _media_store
from falak_ml.tables import _media_texts
from tests import media_data

Image = pytest.importorskip("PIL.Image")


@pytest.mark.parametrize(
    ("cell", "expected"),
    [
        ("a.jpg; b.jpg", ["a.jpg", "b.jpg"]),
        ("a.jpg, b.jpg", ["a.jpg", "b.jpg"]),
        ("a.jpg|b.jpg\nc.jpg", ["a.jpg", "b.jpg", "c.jpg"]),
        ("my, photo.jpg", ["my, photo.jpg"]),
        ("['a.jpg']", ["a.jpg"]),
        ("a.jpg; n/a", ["a.jpg"]),
        (None, []),
        ("N/A", []),
        ({"bytes": b"x", "path": "a.jpg"}, [b"x"]),
        ({"bytes": None, "path": "a.jpg"}, ["a.jpg"]),
        (["a.jpg", b"y"], ["a.jpg", b"y"]),
        (np.array(["a.jpg", None], dtype=object), ["a.jpg"]),
    ],
)
def test_cells_list_their_files(cell, expected):
    """Names, lists and stored bytes are told apart."""
    assert _media_cells.pieces(cell) == expected


@pytest.mark.parametrize(
    ("cells", "expected"),
    [
        (["a.JPG", "b.webp", None], "image"),
        (["https://x.org/a.png?size=2", "https://x.org/b.png#top"], "image"),
        (["a.pdf", "b.docx; c.txt"], "document"),
        ([b"%PDF-1.7", b"PK\x03\x04"], "document"),
        ([b"\x89PNG", b"\xff\xd8\xff"], "image"),
        ([np.zeros((4, 4), np.uint8)] * 2, "image"),
        (["a.pdf", "b.jpg"], None),
        (["https://x.org/item/1", "https://x.org/item/2"], None),
        (["about.me", "plain words"], None),
        ([{"a": 1}, {"b": 2}], None),
    ],
)
def test_columns_of_files_are_recognized(cells, expected):
    """At least 95 percent of the cells must hold one kind of file."""
    column = pd.Series([None] * len(cells), dtype=object)
    column[:] = cells
    assert _media_cells.role(column) == expected


def test_scripts_without_spaces_are_texts():
    """A Chinese sentence has no four words, but is still a sentence."""
    rng = np.random.default_rng(0)
    marks = [chr(code) for code in range(0x4E00, 0x4E60)]
    texts = ["".join(rng.choice(marks, 20)) for _ in range(40)]
    found = _columns.inspect(pd.DataFrame({"note": texts}), {})
    assert found[0].role == "text"


def test_folders_are_tried_in_turn(tmp_path):
    """The first folder that has the file wins."""
    for name, content in (("one", b"1"), ("two", b"2")):
        (tmp_path / name).mkdir()
        (tmp_path / name / f"{name}.txt").write_bytes(content)
        (tmp_path / name / "both.txt").write_bytes(content)
    files = _media_cells.Files([tmp_path / "one", tmp_path / "two"], False)
    assert files.load("both.txt") == b"1"
    assert files.load("two.txt") == b"2"
    assert files.load(str(tmp_path / "two" / "both.txt")) == b"2"
    with pytest.raises(ValueError, match="doesn't exist"):
        files.load("one")


def test_files_outside_the_chosen_folders_stay_closed(tmp_path):
    """A table can't make the reader open what the user did not allow."""
    for name in ("open", "open/.keys", "closed"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "a.txt").write_bytes(name.encode())
    allowed, closed = tmp_path / "open", tmp_path / "closed" / "a.txt"
    (allowed / "link.txt").symlink_to(closed)
    (tmp_path / "way").symlink_to(allowed)
    files = _media_cells.Files([allowed], False, [tmp_path / "way"])
    assert files.load("a.txt") == b"open"
    assert files.load(str(allowed / "a.txt")) == b"open"
    assert files.load(str(tmp_path / "way" / "a.txt")) == b"open"
    names = ("../closed/a.txt", "link.txt", ".keys/a.txt", "missing.txt")
    for name in (*names, str(closed), "~/a.txt"):
        with pytest.raises(ValueError, match="folders that may be used"):
            files.load(name)
    assert _media_cells.Files([allowed], False).load(str(closed)) == b"closed"


def test_large_files_of_strangers_are_left_out(tmp_path, monkeypatch):
    """Such a file could fill the memory. Your own table may name any size."""
    monkeypatch.setattr(_media_cells, "_MOST_BYTES", 4)
    (tmp_path / "a.txt").write_bytes(b"1234")
    (tmp_path / "b.txt").write_bytes(b"12345")
    files = _media_cells.Files([tmp_path], False, only_in=[tmp_path])
    assert files.load("a.txt") == b"1234"
    with pytest.raises(ValueError, match="larger than 50 MB"):
        files.load("b.txt")
    assert _media_cells.Files([tmp_path], False).load("b.txt") == b"12345"


def test_web_addresses_need_permission(tmp_path, monkeypatch):
    """Nothing is downloaded unless the user allows it."""
    asked = []

    def answer(address, timeout):
        asked.append((address, timeout))
        return io.BytesIO(b"12345")

    monkeypatch.setattr(_media_cells.request, "urlopen", answer)
    address = "https://example.com/a.jpg"
    with pytest.raises(ValueError, match="see allow_urls=True"):
        _media_cells.Files([tmp_path], urls=False).load(address)
    assert not asked
    files = _media_cells.Files([tmp_path], urls=True)
    assert files.load(address) == b"12345"
    assert asked == [(address, 30)]
    monkeypatch.setattr(_media_cells, "_MOST_BYTES", 4)
    with pytest.raises(ValueError, match="larger than 50 MB"):
        files.load(address)


def test_failed_downloads_are_listed(monkeypatch):
    """A dead link becomes a gap, not an error."""

    def fail(address, timeout):
        raise urllib.error.URLError(f"no answer from {address} in {timeout}")

    monkeypatch.setattr(_media_cells.request, "urlopen", fail)
    reader = _media_read.Reader(
        media_data.settings(None, allow_urls=True), {"photo": "image"}
    )
    address = "https://example.com/a.jpg"
    frame = pd.DataFrame({"photo": [None, address, address]})
    cells, unread = reader.read(frame)
    assert not any(cell.prints for cell in cells["photo"])
    assert unread["row"].tolist() == [1]
    assert "no answer" in unread["problem"].iat[0]


def _saved(photo, **options) -> bytes:
    stream = io.BytesIO()
    photo.save(stream, **options)
    return stream.getvalue()


def _drawing() -> np.ndarray:
    """Draws a dark corner on a wide bright picture."""
    pixels = np.full((40, 60, 3), 200, np.uint8)
    pixels[:10, :20] = 10
    return pixels


def test_photos_are_turned_upright():
    """Cameras store a turned picture with a note about the turn."""
    upright = Image.fromarray(_drawing())
    note = Image.Exif()
    note[0x0112] = 6  # Turn by 90 degrees to the right when shown.
    turned = upright.transpose(Image.Transpose.ROTATE_90)
    photo, size = _media_photos.open_photo(
        _saved(turned, format="PNG", exif=note)
    )
    np.testing.assert_array_equal(np.asarray(photo), _drawing())
    assert size == (60, 40)


def test_see_through_areas_become_white():
    """The hidden color behind a cut-out must not count."""
    pixels = np.dstack([_drawing(), np.full((40, 60), 255, np.uint8)])
    pixels[20:, :, :] = (255, 0, 0, 0)
    photo, _ = _media_photos.open_photo(
        _saved(Image.fromarray(pixels), format="PNG")
    )
    found = np.asarray(photo)
    np.testing.assert_array_equal(found[20:], 255)
    np.testing.assert_array_equal(found[:20], _drawing()[:20])


def test_scientific_pictures_keep_their_contrast():
    """Values above 255 are scaled instead of cut off."""
    values = np.linspace(1000, 5000, 64 * 64).reshape(64, 64)
    for kind in (np.uint16, np.int32, np.float32):
        stored = _media_photos.stored(values.astype(kind))
        photo, _ = _media_photos.open_photo(stored)
        gray = np.asarray(photo)[:, :, 0].astype(float)
        expected = (values - 1000) / 4000 * 255
        assert np.abs(gray - expected).max() < 1.5


def test_large_photos_shrink_but_keep_their_size():
    """Models never see more than 1,024 pixels per side."""
    large = Image.new("RGB", (3000, 1500), "red")
    for kind in ("JPEG", "PNG"):
        photo, size = _media_photos.open_photo(_saved(large, format=kind))
        assert photo.size == (1024, 512)
        looks = dict(zip(_media_photos.LOOKS, _media_photos.look(photo, size)))
        assert (looks["width"], looks["height"]) == (3000, 1500)
        assert looks["red"] > 0.99 and looks["blue"] < 0.01
        assert looks["contrast"] < 1e-5


def test_documents_are_read_by_format():
    """The first bytes decide, not the file name."""
    read = _media_texts.read
    assert read(media_data.docx("First line\nSecond")) == "First line\nSecond"
    assert read("caf\u00e9".encode("cp1252")) == "caf\u00e9"
    assert read("\ufeffcaf\u00e9".encode("utf-8")) == "caf\u00e9"
    assert read("caf\u00e9".encode("utf-16")) == "caf\u00e9"
    assert read(b"PKs are sold here") == "PKs are sold here"
    with pytest.raises(ValueError, match="isn't a readable .docx"):
        read(b"PK\x03\x04 nothing")
    with pytest.raises(ValueError, match="isn't a text, PDF or .docx file"):
        read(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1\x00\x00")
    with pytest.raises(ValueError, match="is empty"):
        read(b" \n ")


def test_packed_files_have_a_size_limit(monkeypatch):
    """A small file could otherwise unpack to fill the memory."""
    monkeypatch.setattr(_media_texts, "_MOST_XML", 100)
    with pytest.raises(ValueError, match="larger than 200 MB"):
        _media_texts.read(media_data.docx("words " * 50))


def _pdf(text: str) -> bytes:
    """Writes a PDF file with one page by hand."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    parts = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R"
        b" /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    content, places = b"%PDF-1.4\n", []
    for number, part in enumerate(parts, start=1):
        places.append(len(content))
        content += b"%d 0 obj\n%s\nendobj\n" % (number, part)
    table = b"".join(b"%010d 00000 n \n" % place for place in places)
    return content + (
        b"xref\n0 6\n0000000000 65535 f \n%s"
        b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF"
        % (table, len(content))
    )


def test_pdf_files_are_read():
    """Pages without a text layer are named as scans."""
    pytest.importorskip("pypdf")
    assert _media_texts.read(_pdf("Rent is due")).strip() == "Rent is due"
    with pytest.raises(ValueError, match="only scanned pages, see scans=True"):
        _media_texts.read(_pdf(""))
    with pytest.raises(ValueError, match="isn't a readable PDF"):
        _media_texts.read(b"%PDF broken")


def test_docling_reads_scans_when_asked(monkeypatch):
    """PDF and Word files go to docling, other files don't."""
    given = []

    class Converter:
        """Stands in for docling."""

        def convert(self, source):
            """Returns a page of text."""
            given.append((source.name, source.stream.read()))
            document = types.SimpleNamespace(
                export_to_markdown=lambda: "# Rent"
            )
            return types.SimpleNamespace(document=document)

    for name, module in {
        "docling": types.ModuleType("docling"),
        "docling.datamodel": types.ModuleType("docling.datamodel"),
        "docling.document_converter": types.SimpleNamespace(
            DocumentConverter=Converter
        ),
        "docling.datamodel.base_models": types.SimpleNamespace(
            DocumentStream=types.SimpleNamespace
        ),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    _media_texts._converter.cache_clear()
    assert _media_texts.read(b"%PDF scan", scans=True) == "# Rent"
    assert _media_texts.read(b"plain", scans=True) == "plain"
    assert given == [("file.pdf", b"%PDF scan")]
    _media_texts._converter.cache_clear()
    monkeypatch.setitem(sys.modules, "docling.document_converter", None)
    with pytest.raises(ImportError, match="pip install docling onnxruntime"):
        _media_texts.read(b"%PDF", scans=True)


def test_missing_readers_name_the_command(monkeypatch):
    """Without pypdf, a PDF file is listed with what to install."""
    monkeypatch.setitem(sys.modules, "pypdf", None)
    with pytest.raises(ImportError, match=r"falak-ml\[documents\]"):
        _media_texts.read(b"%PDF")
    monkeypatch.setattr(_media_photos, "Image", None)
    with pytest.raises(ImportError, match=r"falak-ml\[images\]"):
        _media_photos.open_photo(b"")


def test_long_documents_are_sampled_from_start_to_end():
    """The first and last passage are always kept, and no word is cut."""
    words = [f"word{index}" for index in range(5000)]
    parts = _media_texts.passages(" ".join(words), 4)
    assert len(parts) == 4
    assert parts[0].startswith("word0 ") and parts[-1].endswith("word4999")
    assert set(" ".join(parts).split()) <= set(words)
    whole = _media_texts.passages(" ".join(words), 1000)
    assert " ".join(whole).split() == words
    # Equal parts, as a short last one would count as much as a long one.
    assert 1150 < min(map(len, whole)) <= max(map(len, whole)) < 1210
    assert _media_texts.passages("short text", 4) == ["short text"]
    dense = "\u4e00\u4e8c" * 500
    assert "".join(_media_texts.passages(dense, 9)) == dense


def test_cells_average_their_photos(tmp_path):
    """Two photos in one cell give the mean of both vectors."""
    for name, shade in (("a.png", 0.0), ("b.png", 1.0)):
        (tmp_path / name).write_bytes(media_data.png(shade, 1))
    reader = _media_read.Reader(
        media_data.settings(tmp_path), {"photo": "image"}
    )
    cells = ["a.png", "b.png", "a.png; b.png", "a.png; gone.png", None]
    found, unread = reader.read(pd.DataFrame({"photo": cells}, index=range(5)))
    first, second, both, half, none = found["photo"]
    np.testing.assert_allclose(
        both.vector, (first.vector + second.vector) / 2, atol=1e-6
    )
    np.testing.assert_array_equal(half.vector, first.vector)
    assert none.vector is None and len(both.outlines) == 2
    assert unread.to_dict("records") == [
        {
            "input": "photo",
            "row": 3,
            "file": "gone.png",
            "problem": "doesn't exist",
        }
    ]


def test_results_are_kept_between_runs(tmp_path):
    """A second store with the same folder finds the first one's results."""
    _media_store.Store(tmp_path).write("model", {"a": b"1", "b": b"2"})
    again = _media_store.Store(tmp_path)
    assert again.read("model", ["a", "b", "c"]) == {"a": b"1", "b": b"2"}
    assert not again.read("other", ["a"])
    many = {str(index): bytes([index % 256]) for index in range(1201)}
    again.write("model", many)
    assert again.read("model", list(many)) == many


def test_damaged_cache_names_the_file(tmp_path):
    """The message says which file to delete."""
    (tmp_path / "falak-media.sqlite").write_bytes(b"not a database" * 100)
    with pytest.raises(ValueError, match="falak-media.sqlite.*Delete"):
        _media_store.Store(tmp_path)


def test_long_runs_announce_their_time_once(monkeypatch, capsys):
    """The first batch also loads the model and is left out."""
    times = iter([100.0, 110.0, 120.0])
    monkeypatch.setattr(_media_read.time, "perf_counter", lambda: next(times))
    clock = _media_read._Clock("photos", 1000)
    for done in (32, 64, 96):
        clock.passed(done)
    message = capsys.readouterr().err
    # 10 seconds for 32 photos leave 292 seconds for the other 936.
    assert message.startswith("Reading photos: about 4.9 minutes for 936 more")
    assert message.count("\n") == 1
