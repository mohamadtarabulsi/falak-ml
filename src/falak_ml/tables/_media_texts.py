# SPDX-License-Identifier: SUL-1.0
"""Reads the text of documents and cuts long ones into passages."""

import functools
import importlib
import io
import itertools
import math
import re
from typing import Any
from xml.etree import ElementTree
import zipfile

import numpy as np

# About 200 English words, which the shortest text models read in full.
_PASSAGE = 1200
_DENSE = 400
# Lao, Thai, Burmese, Khmer, Japanese and Chinese.
_NO_SPACES = re.compile(
    "[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff]"
)
_WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MOST_XML = 200_000_000
EXTRA = "python -m pip install 'falak-ml[documents]'"


def _pages(content: bytes) -> str:
    """Reads the text layer of a PDF file."""
    try:
        library = importlib.import_module("pypdf")
    except ImportError as error:
        raise ImportError(f"PDF files need: {EXTRA}") from error
    try:
        reader = library.PdfReader(io.BytesIO(content))
        pages = [page.extract_text() for page in reader.pages]
    except library.errors.PyPdfError as error:
        raise ValueError(f"isn't a readable PDF file ({error})") from error
    text = "\n".join(pages)
    if pages and not text.strip():
        raise ValueError("holds only scanned pages, see scans=True")
    return text


def _word_file(content: bytes) -> str:
    """Reads the paragraphs and table cells of a .docx file."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            part = archive.getinfo("word/document.xml")
            if part.file_size > _MOST_XML:
                raise ValueError("is larger than 200 MB when unpacked")
            root = ElementTree.fromstring(archive.read(part))
    except (KeyError, zipfile.BadZipFile, ElementTree.ParseError) as error:
        raise ValueError("isn't a readable .docx file") from error
    lines = []
    for paragraph in root.iter(f"{_WORD}p"):
        words = [node.text or "" for node in paragraph.iter(f"{_WORD}t")]
        lines.append("".join(words))
    return "\n".join(lines)


def _plain(content: bytes) -> str:
    """Decodes text, falling back to the usual encoding of older files."""
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return content.decode("utf-16")
    if b"\x00" in content:
        raise ValueError("isn't a text, PDF or .docx file")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("cp1252", errors="replace")


@functools.lru_cache(maxsize=1)
def _converter() -> Any:
    """Loads docling, which recognizes text in scans and tables."""
    try:
        library = importlib.import_module("docling.document_converter")
    except ImportError as error:
        raise ImportError(
            "Scanned pages need: python -m pip install docling onnxruntime"
        ) from error
    return library.DocumentConverter()


def _scanned(content: bytes, ending: str) -> str:
    """Reads a document with docling, including its scans and tables."""
    converter = _converter()
    models = importlib.import_module("docling.datamodel.base_models")
    source = models.DocumentStream(name=ending, stream=io.BytesIO(content))
    return converter.convert(source).document.export_to_markdown()


def read(content: bytes, scans: bool = False) -> str:
    """Returns the text of a .txt, .md, .pdf or .docx file.

    Args:
        content: Bytes of the file. Its first bytes tell the format.
        scans: Whether docling reads PDF and Word files.

    Raises:
        ValueError: The file is broken or has no text.
        ImportError: The library for this format is missing.
    """
    kinds = {
        b"%PDF": ("file.pdf", _pages),
        b"PK\x03\x04": ("file.docx", _word_file),
    }
    name, reader = kinds.get(content[:4], ("", _plain))
    text = _scanned(content, name) if scans and name else reader(content)
    if not text.strip():
        raise ValueError("is empty")
    return text


def tidy(text: str) -> str:
    """Writes every gap as one space and replaces broken characters."""
    return " ".join(text.split()).encode("utf-8", "replace").decode()


def dense(text: str) -> bool:
    """Recognizes scripts without spaces, such as Chinese or Thai."""
    sample = text[:5000]
    return len(_NO_SPACES.findall(sample)) > 0.3 * len(sample) > 0


def passages(text: str, most: int) -> list[str]:
    """Cuts a tidy text into equal parts that a model can read in full.

    Args:
        text: Document of any length.
        most: Passages to keep. A longer document is sampled evenly from its
            first to its last passage.
    """
    size = _DENSE if dense(text) else _PASSAGE
    count = math.ceil(len(text) / size)
    cuts = [0]
    for index in range(1, count):
        aim = index * len(text) // count
        gap = text.rfind(" ", aim - size // 2, aim + 1)
        cuts.append(gap if gap > 0 else aim)
    pairs = itertools.pairwise([*cuts, len(text)])
    parts = [text[start:end].strip() for start, end in pairs]
    if count > most:
        chosen = np.linspace(0, count - 1, most).round().astype(int)
        parts = [parts[index] for index in chosen]
    return parts
