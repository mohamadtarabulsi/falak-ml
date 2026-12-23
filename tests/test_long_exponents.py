# SPDX-License-Identifier: SUL-1.0
"""Codes that look like huge powers of ten don't end the program."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import tables
from falak_ml._commands import _questions
from falak_ml.assistant import _menu
from falak_ml.checks import model_check
from falak_ml.forecast import _messy_text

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
