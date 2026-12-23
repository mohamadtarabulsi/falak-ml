# SPDX-License-Identifier: SUL-1.0
"""One module per command of the falak-ml program.

Each module has HELP, add_arguments(parser) and execute(args). It imports
optional packages only inside execute, so that the program starts without them.
"""

MODULES = {
    "start": "start",
    "auto": "auto",
    "advanced": "advanced",
    "can-predict": "can_predict",
    "explore": "explore",
    "table": "table",
    "time-to-event": "time_to_event",
    "recommend": "recommend",
    "effect": "effect",
    "groups": "groups",
    "check-forecasts": "check_forecasts",
    "check-model": "check_model",
    "check-strategy": "check_strategy",
    "check-chances": "check_chances",
    "price-risk": "price_risk",
    "level-chance": "level_chance",
    "together": "together",
    "options": "options",
    "order-book": "order_book",
    "model-trial": "model_trial",
    "order-plan": "order_plan",
    "use": "use",
    "clean": "clean",
    "unusual": "unusual",
    "find": "find",
    "serve": "serve",
}
