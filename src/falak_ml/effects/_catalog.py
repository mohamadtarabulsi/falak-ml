# SPDX-License-Identifier: SUL-1.0
"""Lists every method that can be picked by name."""

import pandas as pd

from falak_ml.effects import _spend_fit

_ESTIMATOR = "EffectEstimator"
_UPLIFT = "UpliftPredictor"
_EVENT = "event_effect"
_SPEND = "spend_effect"

# Used by, name, description, extra and part of the default comparison.
_ROWS = (
    (_ESTIMATOR, "difference", "Compares the groups as they are", "", True),
    (
        _ESTIMATOR,
        "adjusted",
        "Accounts for the other columns with straight lines. The default for "
        "random treatments",
        "",
        True,
    ),
    (
        _ESTIMATOR,
        "weighting",
        "Counts rows more if their treatment was unlikely. Two values only",
        "",
        True,
    ),
    (
        _ESTIMATOR,
        "doubly_robust",
        "Corrects predicted outcomes by weighted errors (AIPW). The default "
        "for two values",
        "",
        True,
    ),
    (
        _ESTIMATOR,
        "double_ml",
        "Relates what the other columns leave open in outcome and treatment. "
        "Expects one effect for all rows. The default for amounts",
        "",
        True,
    ),
    (
        _UPLIFT,
        "same_for_all",
        "Expects the average effect everywhere",
        "",
        True,
    ),
    (_UPLIFT, "s_learner", "One model with the treatment as input", "", True),
    (_UPLIFT, "t_learner", "One model for each group", "", True),
    (
        _UPLIFT,
        "x_learner",
        "Compares each row with the model of the other group",
        "",
        True,
    ),
    (
        _UPLIFT,
        "r_learner",
        "Relates leftover outcome to leftover treatment with boosted trees",
        "",
        True,
    ),
    (_UPLIFT, "r_linear", "The same with one line per input", "", True),
    (_UPLIFT, "r_curved", "The same with one curve per input", "", True),
    (_UPLIFT, "effect_forest", "The same with a random forest", "", True),
    (
        _UPLIFT,
        "dr_learner",
        "Learns doubly robust effects per row with boosted trees",
        "",
        True,
    ),
    (_EVENT, "before_after", "Average of the periods before", "", True),
    (
        _EVENT,
        "forecast",
        "Continues the series from its own past with the Theta method",
        "",
        True,
    ),
    (
        _EVENT,
        "forecast_yearly",
        "Continues trend and yearly cycle, needs two years of history",
        "",
        True,
    ),
    (
        _EVENT,
        "same_change",
        "Average change of the other places (difference in differences)",
        "",
        True,
    ),
    (
        _EVENT,
        "synthetic_control",
        "Mix of other places that matches the level before",
        "",
        True,
    ),
    (
        _EVENT,
        "synthetic_did",
        "Mix of other places by shape, with weights on dates too",
        "",
        True,
    ),
    (
        _EVENT,
        "augmented",
        "Synthetic control corrected by ridge regression",
        "",
        True,
    ),
)


def models() -> pd.DataFrame:
    """Lists the methods you can pick by name with models=[...].

    Returns:
        One row per method with where to use it, a description, the extra to
        install and whether it takes part when models is left out.
    """
    spend = [
        (_SPEND, name, text, "", True)
        for name, text in _spend_fit.MODELS.items()
    ]
    return pd.DataFrame(
        [*_ROWS, *spend],
        columns=["used_by", "name", "description", "extra", "default"],
    )
