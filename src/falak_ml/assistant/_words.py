# SPDX-License-Identifier: SUL-1.0
"""Prepares text from a user's file for a language model.

Names and cells can hold anything, including sentences that look like orders to
the model. They are therefore shortened, freed of characters that a person
can't see, and kept apart from everything that Falak itself says.
"""

from collections import abc
import re
from typing import Any
import unicodedata

LONGEST = 80
_LINE = 400
_LETTERS = 16_000
CUT = (
    f"CUT: only about the first {_LETTERS:,} letters are here. The user can "
    "open the file in the folder to see the rest."
)
# Control, format, private and unassigned characters show nothing on screen.
_UNSEEN = ("Cc", "Cf", "Co", "Cs", "Cn")
# So do these, which count as marks or letters.
_BLANK = re.compile(
    "[\u034f\u115f\u1160\u3164\uffa0\ufe00-\ufe0f\U000e0100-\U000e01ef]"
)
# Advice for readers who use Python, and the same in words of the tools.
_ADVICE = (
    (r"(?ms)^Next: .*?(\n\n|\Z)", ""),
    (r"Call fit with (\w+)=(\d+)", r'Pass changes={"\1": \2}'),
    (
        r"Pass the rows after training as test, once, at the very end\.",
        "Call check_forecast once the real values are in.",
    ),
    (r"\b(item|made|model)=(?![\w\"'\[])", r'columns={"\1": "..."}'),
)


def _seen(text: str) -> str:
    """Drops characters that a person can't see."""
    text = _BLANK.sub("", text)
    return "".join(c for c in text if unicodedata.category(c) not in _UNSEEN)


def _short(text: str, longest: int) -> str:
    return text if len(text) <= longest else text[: longest - 1] + "…"


def plain(value: Any, longest: int = LONGEST) -> str:
    """Writes a value on one line without invisible characters."""
    text = _seen(" ".join(str(value).split()))
    return _short(" ".join(text.split()), longest)


def lines(text: str, longest: int = _LINE) -> str:
    """Cleans a report, keeps its line breaks and says if it is cut."""
    rows, size = [], 0
    for row in text.splitlines():
        rows.append(_short(_seen(row.expandtabs(4)).rstrip(), longest))
        size += len(rows[-1]) + 1
        if size > _LETTERS:
            rows[-1] = CUT
            break
    return "\n".join(rows)


def for_tools(text: str) -> str:
    """Rewrites advice for Python so that an assistant can follow it."""
    for pattern, words in _ADVICE:
        text = re.sub(pattern, words, text)
    return text


def _key(text: Any, longest: int) -> str:
    """Makes names equal that look the same in an answer."""
    text = unicodedata.normalize("NFC", str(text))
    return plain(text, longest).casefold()


def match(wanted: str, names: abc.Iterable[str], longest: int = LONGEST) -> str:
    """Finds a name by the way it was shown.

    Args:
        wanted: Name as the model wrote it.
        names: Real names, for example of columns.
        longest: Letters of a name that were shown.

    Returns:
        The real name, or the wanted one if none or several fit.
    """
    names = list(names)
    if wanted in names:
        return wanted
    key = _key(wanted, longest)
    found = [name for name in names if _key(name, longest) == key]
    return found[0] if len(found) == 1 else wanted


def named(
    wanted: str | list[str] | None, names: abc.Iterable[str]
) -> str | list[str] | None:
    """Finds one name, each name of a list, or nothing."""
    if isinstance(wanted, str):
        return match(wanted, names)
    return wanted and [match(name, names) for name in wanted]
