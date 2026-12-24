# SPDX-License-Identifier: SUL-1.0
"""Codes and numbers that are too long for a computer don't end the program."""

import pathlib
import re

import numpy as np
import pandas as pd
import pytest

import falak_ml
from falak_ml import tables
from falak_ml._commands import _questions
from falak_ml.assistant import _menu
from falak_ml.checks import model_check
from falak_ml.forecast import _messy_text
from falak_ml.tables import _columns

# As an exponent, 7987739980 doesn't fit into 32 bits.
_CODE = "023e7987739980d2"


def _comments(count: int = 80) -> pd.DataFrame:
    """Makes rows whose identifiers are hexadecimal, like those of forums."""
    rng = np.random.default_rng(0)
    length = rng.integers(5, 90, count)
    codes = [f"{number:016x}" for number in rng.integers(0, 2**62, count)]
    return pd.DataFrame(
        {
            "id": [_CODE, *codes[1:]],
            "length": length,
            "rude": np.where(length + rng.normal(0, 9, count) > 50, "y", "n"),
        }
    )


@pytest.mark.parametrize("dtype", [object, "string"])
def test_huge_exponent_is_no_number(dtype):
    """The other numbers of the column are read as before."""
    text = pd.Series([_CODE, "1e2147483648", "1E+9999999999", "2.5e3", None])
    found = _messy_text.plain_numbers(text.astype(dtype))
    np.testing.assert_array_equal(
        found.astype(float), [np.nan, np.nan, np.nan, 2500, np.nan]
    )


def test_only_one_function_guesses_whether_text_is_a_number():
    """pandas alone would end the program, and no test may meet the case."""
    folder = pathlib.Path(falak_ml.__file__).parent
    calls = re.compile(r"to_numeric\([^=]*errors=.coerce")
    found = [
        path.name
        for path in folder.rglob("*.py")
        if calls.search(path.read_text(encoding="utf-8"))
    ]
    assert found == ["_messy_text.py"]


def test_table_with_such_codes_is_learned(tmp_path):
    """The menu lists its questions and a model ignores the codes."""
    path = tmp_path / "comments.csv"
    _comments().to_csv(path, index=False)
    assert "rude" in _questions.overview(path).questions[0].text
    model = tables.TablePredictor("rude").fit(path, preset="fast", folds=2)
    roles = model.columns().set_index("name")["role"]
    assert roles["id"] == "ignored"


# pylint: disable=protected-access
def test_results_with_such_codes_are_read_again(tmp_path):
    """The model check and the assistant read files that hold them."""
    path = tmp_path / "comments.csv"
    _comments().to_csv(path, index=False)
    assert model_check._loaded(path, False)["id"][0] == _CODE
    (tmp_path / "report.txt").write_text("Fine.", encoding="utf-8")
    assert _CODE in str(_menu._shown(str(tmp_path)))


@pytest.mark.parametrize("dtype", [object, "string"])
def test_numbers_beyond_64_bits_are_read(dtype):
    """Amounts of any length are numbers. Codes of one length stay text."""
    text = pd.DataFrame(
        {
            "wei": ["1000000000000000000000", "5", None],
            "account": ["12345678901234567890", "1" * 20, None],
            "share": ["0.1234567890123456", "0.9234567890123456", None],
            "count": ["7", "8", None],
        },
        dtype=dtype,
    )
    found = _columns.convert(text)
    assert found["wei"].tolist()[:2] == [1e21, 5]
    assert found["account"].tolist()[:2] == ["12345678901234567890", "1" * 20]
    assert found["share"].tolist()[:2] == [
        0.1234567890123456,
        0.9234567890123456,
    ]
    assert found["count"].tolist()[:2] == [7, 8]


def test_table_with_puzzles_is_learned(tmp_path):
    """A column with 81 digits in each row once ended the program."""
    rng, path = np.random.default_rng(0), tmp_path / "puzzles.csv"
    digits = rng.integers(1, 10, (80, 81))
    clues = rng.integers(20, 40, 80)
    pd.DataFrame(
        {
            "puzzle": ["".join(map(str, row)) for row in digits],
            "clues": clues,
            "minutes": 90 - 2 * clues + rng.normal(0, 3, 80).round(1),
        }
    ).to_csv(path, index=False)
    assert _questions.overview(path).questions
    model = tables.TablePredictor("minutes").fit(path, preset="fast", folds=2)
    assert model.columns().set_index("name")["role"]["clues"] == "number"
    assert len(model.predict(path)) == 80
