# SPDX-License-Identifier: SUL-1.0
"""Leaves out the total and the notes that end a spreadsheet."""

from collections import abc
import re
from typing import Any

import pandas as pd

from falak_ml.forecast import _messy_text
from falak_ml.tables import _columns
from falak_ml.tables import _written

# Words in English, German, French, Spanish, Italian, Portuguese and Dutch.
_TOTALS = set(
    "total totals subtotal sub-total sum σ ∑ gesamt gesamtsumme gesamtbetrag "
    "gesamtergebnis insgesamt summe summen endsumme zwischensumme totaux "
    "sous-total somme totales suma sumas totale totali subtotale somma totais "
    "soma totaal eindtotaal subtotaal som".split()
)
_TWO_WORDS = {
    "grand total",
    "overall total",
    "total général",
    "total general",
    "total geral",
    "suma total",
    "soma total",
    "totale generale",
    "totale complessivo",
    "totaal generaal",
}
# Words of other rows below a total.
_OTHERS = set(
    "average avg mean ø mittelwert mittel durchschnitt schnitt moyenne "
    "promedio media média gemiddelde median min max minimum maximum count "
    "anzahl nombre número aantal".split()
)
# Rows at the end that can hold a total or stand below it.
_LAST = 6
# Rows above from which a sum is no accident.
_FEWEST = 3
# Relative distance of a sum that was rounded.
_NEAR = 0.002


def _filled(row: pd.Series) -> dict[str, Any]:
    """Returns the cells of a row that hold something, by their column."""
    return row[~_messy_text.is_blank(row)].to_dict()


def _text(cell: Any) -> str:
    return str(cell).strip(": ").casefold()


def _first_word(cell: Any) -> str:
    return re.split(r"[\s:(]+", _text(cell), maxsplit=1)[0]


def _usual(name: str, cell: Any, *others: pd.DataFrame | None) -> bool:
    """Tells whether other rows hold the same text in this column."""
    return any(
        name in rows and rows[name].map(_text).eq(_text(cell)).any()
        for rows in others
        if rows is not None
    )


def _sizes(rows: pd.DataFrame, names: abc.Iterable[str]) -> list[str]:
    """Compares the numbers of the last row with those above it.

    Returns:
        Whether each number is the sum of those above, at least half as large
        (large), or neither (usual). Cells without a number are left out.
    """
    found = []
    for name in names:
        unit = _written.unit(rows[name].dropna().astype(str))
        numbers = _columns.read_numbers(_written.without(rows[name], unit))
        number, above = numbers.iloc[-1], numbers.iloc[:-1].dropna()
        if pd.isna(number) or above.empty:
            continue
        total, top = above.sum(), above.max()
        if top < total and abs(number - total) <= _NEAR * total:
            found.append("sum")
        elif len(above) >= _FEWEST and number > max(top, total / 2):
            found.append("large")
        else:
            found.append("usual")
    return found


def _label(
    cells: dict[str, Any], above: pd.DataFrame, known: pd.DataFrame | None
) -> str:
    """Returns the first cell with a word for a total, if there is one."""
    for name, cell in cells.items():
        if _first_word(cell) in _TOTALS or _text(cell) in _TWO_WORDS:
            if not _usual(name, cell, above, known):
                return str(cell).strip()
    return ""


def _reason(rows: pd.DataFrame, known: pd.DataFrame | None) -> str | None:
    """Says what shows that the last row is a total, or returns nothing.

    A company can be called Total, and a product Total Care. So the numbers
    have to fit as well, unless a row holds nothing but the word. In a short
    table, a count is often the sum of those above by chance. So without a
    word, a total holds nothing but sums.
    """
    cells, before = (_filled(rows.iloc[place]) for place in (-1, -2))
    label = _label(cells, rows[:-1], known)
    # A total without a word lacks something that the row above it has.
    if not label and cells.keys() >= before.keys():
        return None
    sizes = _sizes(rows, cells)
    if _text(label) in _TOTALS | _TWO_WORDS:
        alone = len(cells) == 1 < len(before)
        fits = alone or set(sizes) - {"usual"}
        return f"the word {label}" if fits else None
    if "sum" not in sizes or len(rows) <= _FEWEST:
        return None
    if label:
        return f"the word {label.split()[0]}"
    only = len(sizes) == len(cells) and "usual" not in sizes
    return "the sum of the others" if only else None


def _aside(row: pd.Series, *others: pd.DataFrame | None) -> bool:
    """Tells whether a row can stand below a total, as notes and means do."""
    cells = _filled(row)
    if len(cells) > 1:
        cells = {
            name: cell
            for name, cell in cells.items()
            if _first_word(cell) in _TOTALS | _OTHERS
        }
    return any(not _usual(name, cell, *others) for name, cell in cells.items())


def complete(
    frame: pd.DataFrame, known: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Leaves out blank rows, and a total at the end with what is below it.

    Args:
        frame: Table as it is in the file.
        known: Training rows, if these are the rows to predict. A word that
            they hold as well, such as a company called Total, is no total.

    Returns:
        The other rows, and what to say about those left out.
    """
    blank, notes = _messy_text.empty_rows(frame), []
    if count := blank.sum():
        rows = "1 blank row was" if count == 1 else f"{count:,} blank rows were"
        notes.append(f"{rows} left out")
    frame = frame[~blank]
    size, note = len(frame), None
    for end in range(len(frame), max(1, len(frame) - _LAST), -1):
        rows = frame[:end]
        if reason := _reason(rows, known):
            size, count = end - 1, len(frame) - end + 1
            note = f"The last row was left out, since it holds {reason}"
            if count > 1:
                note = (
                    f"The last {count} rows were left out, since the first of "
                    f"them holds {reason}"
                )
        if not _aside(rows.iloc[-1], rows[:-1], known):
            break
    return frame[:size], [*notes, *filter(None, [note])]
