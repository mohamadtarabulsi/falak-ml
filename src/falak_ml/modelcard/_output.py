# SPDX-License-Identifier: SUL-1.0
"""Emit identical section data as Markdown or standalone HTML."""

import html
import re

from falak_ml.modelcard import _sections

_TITLE = "Validation model card"
_INTRO = (
    "This card displays values as recorded by the run. "
    "Blank cells indicate missing values. Reserved outcomes require "
    "an applied reservation and a recorded look."
)
_MISSING = "Not recorded in this run"
_STYLE = """
body { margin: 3rem auto; max-width: 65rem; padding: 0 1rem;
       font: 1rem/1.5 system-ui, sans-serif; color: #13283c; }
h2 { margin: 2rem 0 0; font-size: 1.25rem; }
p { overflow-wrap: anywhere; }
.source { color: #455c6b; margin: .25rem 0 .75rem; font-size: .9rem; }
div { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; }
th, td { padding: .5rem .75rem; border-bottom: 1px solid #cedae2;
         text-align: left; vertical-align: top; overflow-wrap: anywhere; }
th { background: #eaf1f6; }
td:first-child { width: 35%; }
"""


def _text(value: str) -> str:
    return "<br>".join(html.escape(value, quote=False).splitlines())


def _md_row(cells: tuple[str, ...]) -> str:
    # Escape punctuation that starts links or formatting inside Markdown tables.
    escaped = (
        re.sub(r"([\\|`*_~\[\]])", r"\\\1", _text(cell)) for cell in cells
    )
    return "| " + " | ".join(escaped) + " |"


def emit_md(sections: tuple[_sections.Section, ...]) -> str:
    """Render GitHub-flavored Markdown tables.

    Args:
        sections: Ordered sections with plain text values.

    Returns:
        The model card as Markdown.
    """
    out = [f"# {_TITLE}", "", _INTRO, ""]
    missing = []
    for section in sections:
        if not section.rows:
            missing.append(section.title)
            continue
        out.extend((f"## {section.title}", "", f"`{section.source}`", ""))
        out.append(_md_row(section.headers))
        out.append(_md_row(tuple("---" for _ in section.headers)))
        out.extend(_md_row(row) for row in section.rows)
        out.append("")
    if missing:
        out.extend((f"## {_MISSING}", ""))
        out.extend(f"- {title}" for title in missing)
        out.append("")
    return "\n".join(out)


def _html_table(section: _sections.Section) -> str:
    head = "".join(
        f'<th scope="col">{_text(header)}</th>' for header in section.headers
    )
    body = "".join(
        "<tr>" + "".join(f"<td>{_text(cell)}</td>" for cell in row) + "</tr>"
        for row in section.rows
    )
    return (
        f"<div><table><thead><tr>{head}</tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


def emit_html(sections: tuple[_sections.Section, ...]) -> str:
    """Render a standalone HTML document with all stored text escaped.

    Args:
        sections: Ordered sections with plain text values.

    Returns:
        The model card as HTML.
    """
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{_TITLE}</title><style>{_STYLE}</style></head><body>",
        f"<main><h1>{_TITLE}</h1><p>{_INTRO}</p>",
    ]
    missing = []
    for section in sections:
        if not section.rows:
            missing.append(section.title)
            continue
        parts.append(f"<h2>{_text(section.title)}</h2>")
        parts.append(f'<p class="source">{_text(section.source)}</p>')
        parts.append(_html_table(section))
    if missing:
        parts.append(f"<h2>{_MISSING}</h2><ul>")
        parts.extend(f"<li>{_text(title)}</li>" for title in missing)
        parts.append("</ul>")
    parts.append("</main></body></html>\n")
    return "\n".join(parts)
