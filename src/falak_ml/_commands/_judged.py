# SPDX-License-Identifier: SUL-1.0
"""Recognizes tables whose results are known and need to be judged."""

import pandas as pd

from falak_ml._commands import _asking
from falak_ml._commands import _guesses
from falak_ml.forecast import _past_columns
from falak_ml.forecast import _past_subject
from falak_ml.forecast import _profits
from falak_ml.markets import _book_columns
from falak_ml.markets import _chain_columns
from falak_ml.markets import _price_columns
from falak_ml.tables import chances

# Prices needed to tell how bad a day can get.
_HISTORY = 300


def _forecasts(
    frame: pd.DataFrame, typed: pd.DataFrame, file: str
) -> list[_asking.Question]:
    """Recognizes forecasts that were made before."""
    try:
        parts = ("date", "forecast", "actual")
        names = _past_columns.find(frame, {}, parts).names["forecast"]
    except ValueError:
        names = []
    names = [names] if isinstance(names, str) else names
    # The one number beside the sales may as well be a price.
    if any(map(_past_subject.is_forecast, names)):
        return [
            _asking.Question(
                "Were these forecasts any good?",
                ("check-forecasts", file),
                "it has forecasts beside what happened",
            )
        ]
    if (pair := _guesses.models(typed)) is None:
        return []
    live, new = pair
    return [
        _asking.Question(
            f"Is {new} better than {live}?",
            (
                *("model-trial", file, "--live", live, "--new", new),
                *("--actual", _guesses.first(typed, "actual")),
            ),
            "it has two forecasts beside what happened",
        )
    ]


def _strategy(frame: pd.DataFrame, file: str) -> list[_asking.Question]:
    """Recognizes trades, daily results and the value of an account."""
    if (names := _profits.recognized(frame)) is None:
        return []
    chosen = ("--returns", *names) if names else ()
    command = ("check-strategy", file, *chosen)
    count = max(1, len(names))
    text = "Are these strategies" if count > 1 else "Is this strategy"
    tried = _asking.Blank("How many ideas did you try?", "text", str(count))
    return [
        _asking.Question(
            f"{text} skill or luck?",
            (*command, "--tried", tried),
            "it has trades, returns or the value of an account",
        )
    ]


def _chances(frame: pd.DataFrame, file: str) -> list[_asking.Question]:
    """Recognizes prices of event contracts and other stated chances."""
    if (found := chances.recognized(frame)) is None:
        return []
    chance, outcome = found
    return [
        _asking.Question(
            f"Are the chances in {chance} honest?",
            (
                *("check-chances", file, "--chance", chance),
                *("--outcome", outcome),
            ),
            f"{chance} holds chances and {outcome} says what happened",
        )
    ]


def _options(frame: pd.DataFrame, file: str) -> list[_asking.Question]:
    """Recognizes the prices of options."""
    if not _chain_columns.recognized(frame):
        return []
    command = ("options", file)
    if not {"moment", "traded"} & _chain_columns.names(frame).keys():
        day = _asking.Blank("When were these prices quoted?", "text", "")
        command = (*command, "--on", day)
    return [
        _asking.Question(
            "What do these option prices expect?",
            command,
            "it has strikes, expiry dates and prices",
        )
    ]


def _book(frame: pd.DataFrame, file: str) -> list[_asking.Question]:
    """Recognizes the best bids and asks over time."""
    if not _book_columns.recognized(frame):
        return []
    text = "Does this order book tell where the price goes next?"
    why = "it has the best bids and asks with their sizes"
    return [_asking.Question(text, ("order-book", file), why)]


def prices(frame: pd.DataFrame, file: str) -> list[_asking.Question]:
    """Recognizes the prices of a market, whose next move can't be known."""
    if len(frame) < _HISTORY:
        return []
    several = [
        _asking.Question(
            "Which of these prices move together? Tests every pair",
            ("together", file),
            "it has the prices of several things",
        )
    ] * _price_columns.several(frame)
    if not _price_columns.recognized(frame):
        return several
    level = _asking.Blank("Which price?", "text")
    end = _asking.Blank("How many rows of the table ahead?", "text", "1")
    return [
        _asking.Question(
            "How much could be lost with this price on a bad day?",
            ("price-risk", file),
            "it has market prices over time",
        ),
        _asking.Question(
            "What is the chance that it ends above a price that I choose?",
            ("level-chance", file, "--level", level, "--ahead", end),
            "it has market prices over time",
        ),
    ][: 1 if several else 2] + several


def questions(
    frame: pd.DataFrame, typed: pd.DataFrame, file: str
) -> list[_asking.Question]:
    """Lists the questions about results that are already known.

    Args:
        frame: Table as it was read.
        typed: The same table with numbers and dates read from text.
        file: Path of the table.
    """
    return [
        *_options(frame, file),
        *_book(frame, file),
        *_strategy(frame, file),
        *_chances(frame, file),
        *_forecasts(frame, typed, file),
    ]
