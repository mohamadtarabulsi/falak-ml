# SPDX-License-Identifier: SUL-1.0
"""Asks a larger language model on this computer which column a wish means.

Programs such as Ollama and LM Studio run open models and answer over the same
kind of web address. The model sees the columns twice, in two orders, as it
prefers what stands first. If it picks the same column both times, it is right
far more often.
"""

from __future__ import annotations

from collections import abc
import json
import os
import random
import re
import urllib.error
import urllib.request

ADDRESS = "FALAK_ML_READER"
_MODEL = "FALAK_ML_READER_MODEL"
_SECONDS = 300
_CHOICES = 3
_REQUEST = """\
A person has a table and says in a few words what they want to know. Which \
column of the table holds that answer, so that a model should learn to predict \
it from the other columns?

Table: {file}
Columns:
{columns}

The person says: "{wish}"

Answer with the numbers of the {count} likeliest columns only, the best one \
first, such as 4, 1, 7."""


def address() -> str:
    """Returns the address of the server that the user set, if any."""
    given = os.environ.get(ADDRESS, "")
    return (
        given.rstrip("/") if given.startswith(("http://", "https://")) else ""
    )


def _answer(request: str) -> str:
    """Sends a request and returns the text of the answer.

    Raises:
        OSError: If the server isn't there or doesn't answer as expected.
    """
    body = {
        "model": os.environ.get(_MODEL, ""),
        "messages": [{"role": "user", "content": request}],
        "temperature": 0,
        "max_tokens": 1000,
        # Two ways to skip a long chain of thoughts. Servers ignore the other.
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    web = urllib.request.Request(
        f"{address()}/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(web, timeout=_SECONDS) as stream:
            found = json.load(stream)["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as error:
        with error:
            said = error.read().decode(errors="replace")[:200]
        raise OSError(f"{address()} answered {error.code}: {said}") from error
    except (ValueError, LookupError, TypeError) as error:
        raise OSError(f"{address()} gave no usable answer") from error
    return re.sub(r"(?s)<think>.*?</think>", "", found or "")


def _picked(
    wish: str,
    file: str,
    columns: abc.Sequence[tuple[str, abc.Sequence[str]]],
) -> list[str]:
    """Returns the names that the model picks, the best one first."""
    lines = []
    for place, (name, values) in enumerate(columns, 1):
        shown = ", ".join(values)[:80]
        lines.append(f"{place}. {name[:60]} (for example {shown})")
    count = min(_CHOICES, len(columns))
    request = _REQUEST.format(
        file=file, columns="\n".join(lines), wish=wish, count=count
    )
    places = [int(found) for found in re.findall(r"\d+", _answer(request))]
    names = [columns[n - 1][0] for n in places if 0 < n <= len(columns)]
    return [*dict.fromkeys(names)][:count]


def order(
    wish: str,
    file: str,
    columns: abc.Sequence[tuple[str, abc.Sequence[str]]],
) -> tuple[list[str], bool]:
    """Orders the columns by how well they fit a wish.

    Args:
        wish: What someone wants to know, in their words.
        file: Name of the file.
        columns: Name and some values of each column.

    Returns:
        All names, the likeliest first, and whether the model picked the first
        one both times.

    Raises:
        OSError: If the server doesn't answer.
    """
    mixed = random.Random(0).sample(columns, len(columns))
    first, second = (_picked(wish, file, part) for part in (columns, mixed))
    points = {name: 0 for name, _ in columns}
    for names in (first, second):
        for place, name in enumerate(names):
            points[name] += _CHOICES - place
    # Equal points keep the order of the first answer.
    listed = dict.fromkeys([*first, *points])
    found = sorted(listed, key=points.__getitem__, reverse=True)
    return found, bool(first) and first[:1] == second[:1]
