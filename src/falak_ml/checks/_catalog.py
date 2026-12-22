# SPDX-License-Identifier: SUL-1.0
"""Lists the checks that come with Falak ML."""

from falak_ml.checks import _change_checks as change
from falak_ml.checks import _claim_checks as claims
from falak_ml.checks import _data_checks as data
from falak_ml.checks import _forecast_checks as forecasts
from falak_ml.checks import _registry
from falak_ml.checks import _score_checks as scores

_ROWS = (
    ("answers", "Gives a usable answer for every row", scores.answers),
    ("baseline", "Beats a trivial guess", scores.baseline),
    ("leaks", "No input gives the answer away", data.leaks),
    ("seen", "Tested on rows it was not trained on", data.seen),
    ("groups", "Holds in every group", scores.groups),
    ("latest", "Not worse on the latest dates", scores.latest),
)
# These ask the model again, so stored predictions can't answer them.
_QUESTIONS = (
    ("future", "Later rows don't change earlier answers", change.future),
    ("order", "Row and column order don't matter", change.order),
    ("alone", "A row alone gets the same answer", change.alone),
    ("noise", "Tiny changes stay tiny", change.noise),
    ("irrelevant", "Ignores what must not matter", change.irrelevant),
    ("repeat", "Gives the same answer twice", change.repeat),
    ("missing", "Copes with missing values", change.missing),
    ("categories", "Copes with new categories", change.categories),
    ("speed", "Fast enough", change.speed),
)
# These also work for a model whose answers change by themselves.
_RANDOM_TOO = ("repeat", "missing", "categories", "speed")
_FORECASTS = (
    ("answers", "Gives a number for every item and date", forecasts.answers),
    ("baseline", "Beats repeating what was known", forecasts.baseline),
    ("leaks", "Doesn't know the outcome", forecasts.leaks),
    ("bias", "Neither too high nor too low on average", forecasts.bias),
    ("ranges", "Ranges hold as often as they claim", forecasts.ranges),
    ("groups", "Holds for every item", forecasts.groups),
    ("latest", "Not getting worse over time", forecasts.latest),
    ("future", "Later values don't change it", forecasts.future),
    ("order", "Item order doesn't matter", forecasts.order),
    ("noise", "Tiny changes stay tiny", forecasts.noise),
    ("units", "Another unit gives the same forecast", forecasts.units),
    ("repeat", "Gives the same answer twice", forecasts.repeat),
    ("missing", "Copes with a missing value", forecasts.missing),
    ("speed", "Fast enough", forecasts.speed),
)
_COMPARE_ANSWERS = ("future", "order", "noise", "units")


def fill() -> None:
    """Registers every check in the order of the reports."""
    register = _registry.register
    for name, title, run in _ROWS:
        register(name, title, run, tasks=_registry.TABLES)
    title = "Chances mean what they say"
    register(
        "probabilities", title, claims.probabilities, tasks=_registry.CLASSES
    )
    title = "Ranges hold as often as they claim"
    register("ranges", title, claims.ranges, tasks=("regression",))
    for name, title, run in _QUESTIONS:
        steady = name not in _RANDOM_TOO
        run = change.asks_again(run, steady)
        register(name, title, run, tasks=_registry.TABLES)
    for name, title, run in _FORECASTS:
        if name in _COMPARE_ANSWERS:
            run = forecasts.steady(run)
        register(name, title, run, tasks=(_registry.FORECAST,))
