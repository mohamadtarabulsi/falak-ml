# SPDX-License-Identifier: SUL-1.0
"""Finds the part of Falak ML that does what someone describes."""

import argparse
import collections
import importlib.resources
import json
import math
import re

HELP = "Say what you want to do and find the command or guide for it"

ADDRESS = "https://mohamadtarabulsi.github.io/falak-ml/"
# The page of each command and what people ask when they need it.
QUESTIONS = {
    "auto": ("auto", "What comes next? Forecast sales, visits or prices"),
    "can-predict": ("can-it-be-predicted", "Can this be forecast at all?"),
    "advanced": ("advanced", "Forecast with settings that you choose"),
    "order-plan": ("order-plan", "How much stock should I order today?"),
    "explore": (
        "every-column",
        "What can this table predict? Tries every column by itself",
    ),
    "table": ("tables", "Fill blank cells or predict churn, price or risk"),
    "time-to-event": ("survival", "When will a customer leave or it fail?"),
    "effect": ("effects", "Did a discount, campaign or ad spend work?"),
    "recommend": ("recommend", "What should each customer see next?"),
    "groups": ("groups", "Which customers, shops or series are alike?"),
    "unusual": ("unusual", "Which days or rows are far from usual?"),
    "clean": ("cleaning", "Repair a messy table with dates"),
    "check-forecasts": ("check-forecasts", "Were old forecasts any good?"),
    "check-model": ("check-a-model", "Can I trust a model I already have?"),
    "check-strategy": (
        "check-strategy",
        "Is a trading strategy skill or luck? Stocks, crypto, options",
    ),
    "check-chances": (
        "check-chances",
        "Are chances honest? Prediction market prices or scores",
    ),
    "price-risk": (
        "price-risk",
        "How much could I lose? Volatility, worst days, value at risk",
    ),
    "level-chance": (
        "level-chance",
        "Will Bitcoin or a stock end above a price? Event contracts",
    ),
    "together": (
        "prices-together",
        "Which stocks or coins move together? Pairs, correlation",
    ),
    "options": (
        "option-chains",
        "What do option prices expect? Volatility, Greeks, dealers",
    ),
    "order-book": (
        "order-books",
        "Do bids and asks tell the next move? Order book, spread",
    ),
    "model-trial": ("model-trial", "Should a new model replace the old one?"),
    "use": ("saved-models", "Open a saved model and predict new rows"),
    "serve": ("assistant", "Let Claude or ChatGPT do all of this"),
}
_SHOWN = 6
_SMALL = frozenset(
    "a an and any are as at be by can do does for from have how i if in is it "
    "me my of on or our should that the their this to use want was we what "
    "when which will with without would you your".split()
)
_ENDINGS = re.compile(r"(ing|ies|es|s|ed|y|e)$")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declares the description."""
    parser.add_argument(
        "words",
        nargs="*",
        help="what you want to do, such as: price of a competitor. Without "
        "words, every command is listed",
    )


def _stems(text: str) -> list[str]:
    """Cuts a text into words, so that prices and price are the same."""
    words = re.findall(r"[a-z0-9]+", text.casefold())
    return [
        _ENDINGS.sub("", word) if len(word) > 3 else word
        for word in words
        if word not in _SMALL
    ]


def guides() -> dict[str, tuple[str, str]]:
    """Returns the title of every guide and what it is about, by its page."""
    source = importlib.resources.files("falak_ml._commands") / "guides.json"
    pages = json.loads(source.read_text(encoding="utf-8"))
    return {
        page: (title, " ".join(rest)) for page, (title, *rest) in pages.items()
    }


def _bags() -> dict[str, dict[str, int]]:
    """Weighs the words of each guide. Those in the title count three times."""
    asked, bags = {page: words for page, words in QUESTIONS.values()}, {}
    for page, (title, about) in guides().items():
        bag = dict.fromkeys(_stems(about), 1)
        name = _stems(title) + _stems(asked.get(page, ""))
        bags[page] = bag | dict.fromkeys(name, 3)
    return bags


def _weight(word: str, bag: dict[str, int]) -> int:
    """Weighs a word in a guide. Leak also finds leakage."""
    return max(
        (n for known, n in bag.items() if known.startswith(word)), default=0
    )


def search(text: str, count: int = _SHOWN) -> list[str]:
    """Ranks the guides by the words they share with a description.

    Args:
        text: What someone wants to do.
        count: Most guides to return.

    Returns:
        Pages, the best first. Words that few guides have count more.
    """
    bags, scores = _bags(), collections.Counter()
    for word in set(_stems(text)):
        found = {page: _weight(word, bag) for page, bag in bags.items()}
        held = sum(weight > 0 for weight in found.values())
        for page, weight in found.items():
            scores[page] += weight and weight * math.log(len(bags) / held)
    asked = {page for page, _ in QUESTIONS.values()}
    # A page with a command does the work, so it wins a draw.
    ranked = sorted(bags, key=lambda page: (-scores[page], page not in asked))
    return [page for page in ranked[:count] if scores[page] > 0]


def _commands() -> list[str]:
    """Lists every command with the question it answers."""
    width = max(map(len, QUESTIONS))
    return [
        f"  falak-ml {name:<{width}}  {question}"
        for name, (_, question) in QUESTIONS.items()
    ]


def execute(args: argparse.Namespace) -> None:
    """Prints the commands and guides that fit a description.

    Args:
        args: Parsed arguments of the command.
    """
    text, known = " ".join(args.words), guides()
    pages = search(text)
    if not pages:
        if text:
            print(f"Nothing here mentions {text!r}.")
        print("What Falak ML can do:")
        print("\n".join(_commands()))
        print(f"\n{len(known)} guides cover the rest: {ADDRESS}guides/")
        return
    commands = {page: name for name, (page, _) in QUESTIONS.items()}
    for page in pages:
        command = commands.get(page)
        start = f"falak-ml {command}: " if command else ""
        print(f"- {start}{known[page][0]}\n  {ADDRESS}{page}/")
