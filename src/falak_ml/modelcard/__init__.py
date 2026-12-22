# SPDX-License-Identifier: SUL-1.0
"""Render SR 11-7-style model cards from a directory of saved JSON records.

The optional files are manifest.json, walk_forward_report.json and
lockbox_report.json. See examples/fixture_run for a synthetic example.
Only a recorded look on an applied reservation enables lockbox results.
Missing records and fields leave slots empty. The renderer does not compute
metrics, convert units, validate conclusions or infer an approval decision.
"""

import pathlib

from falak_ml.modelcard import _output
from falak_ml.modelcard import _records
from falak_ml.modelcard import _sections


def render_report(run_dir: pathlib.Path, *, output_format: str = "md") -> str:
    """Build a report in memory using stored values only.

    Args:
        run_dir: Directory containing the run's UTF-8 JSON files.
        output_format: Either "md" for Markdown or "html" for standalone HTML.

    Returns:
        The complete document, including a final newline.

    Raises:
        ValueError: The format is unknown or a record is malformed.
        OSError: The directory or a present file cannot be read.
    """
    if output_format not in ("md", "html"):
        raise ValueError("Expected 'md' or 'html' for output_format")
    sections = _sections.assemble(_records.read_run(run_dir))
    if output_format == "html":
        return _output.emit_html(sections)
    return _output.emit_md(sections)


def write_report(run_dir: pathlib.Path, output: pathlib.Path) -> None:
    """Write a model card in the format selected by its file extension.

    Args:
        run_dir: Directory containing the run's UTF-8 JSON files.
        output: Destination ending in .md or .html.

    Raises:
        ValueError: The destination extension or a record is invalid.
        OSError: The inputs cannot be read or the destination cannot be written.
    """
    document = render_report(run_dir, output_format=output.suffix[1:].lower())
    output.write_text(document, encoding="utf-8")
