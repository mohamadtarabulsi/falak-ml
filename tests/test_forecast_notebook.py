# SPDX-License-Identifier: SUL-1.0
"""Run the forecasting notebook and compare its numbers with those shown."""

import json
from pathlib import Path
import re

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_NUMBER = r"\d+(?:\.\d+)?"


def _rows(lines) -> list[list[float]]:
    """Reads the numbers of each line that shows some."""
    found = [re.findall(_NUMBER, x) for x in lines if "dtype" not in x]
    return [[float(value) for value in row] for row in found if row]


def _near(rows) -> list:
    """Lets the last printed digit differ by one between computers."""
    return [
        pytest.approx(row, abs=0.11 if len(row) == 1 else 0.011) for row in rows
    ]


def test_the_notebook_shows_what_its_code_prints():
    """Its comparison, its plan and the sentence about the error."""
    path = _EXAMPLES / "forecast.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(cell["source"]) for cell in cells]
    lines: list[str] = []
    names = {
        "print": lambda value: lines.extend(str(value).splitlines()),
        "history": pd.read_csv(_EXAMPLES / "daily.csv"),
    }
    exec("from falak_ml import forecast", names)  # pylint: disable=exec-used
    shown = []
    for cell, source in zip(cells, sources, strict=True):
        if "leaderboard()" in source or "predictor.predict()" in source:
            exec(source, names)  # pylint: disable=exec-used
            shown += cell["outputs"][0]["text"]
    assert len(shown) > 8
    assert _rows(shown) == _near(_rows(lines))
    error = re.search(rf"error was still ({_NUMBER})", "\n".join(sources))[1]
    blend = next(line for line in lines if "ensemble" in line)
    assert float(error) == pytest.approx(_rows([blend])[0][1], abs=0.011)
