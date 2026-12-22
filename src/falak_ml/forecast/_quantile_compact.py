# SPDX-License-Identifier: SUL-1.0
"""Keep a deployable quantile selection without fitting any models."""

import dataclasses

from falak_ml.forecast import _predictor_selection as selection
from falak_ml.forecast import _quantile_candidates as candidates


def compact(result, models, finish):
    """Keeps selected recipes and any dependencies of a frozen blend."""
    # Work with the private, complete forecast grids, including pending rows.
    # pylint: disable=protected-access
    requested = selection.quantiles(
        result.model_names, result.model_best, None, models
    )
    failures = None if result._failures is None else {}
    if candidates.BLEND in requested:
        # Every component is needed, including zero-weight inputs that may
        # acquire weight on the next update. Preserve the fitted stack.
        return dataclasses.replace(
            result,
            leaderboard=result.leaderboard.copy(),
            validation=result.validation.copy(),
            future=result.future.copy(),
            fits=result.fits.copy(),
            _failures=failures,
            search=None,
            skipped_models=(),
        )
    recipes = candidates.required(result._models, requested)

    def retain(rows):
        return rows.loc[rows["model"].isin(recipes)].reset_index(drop=True)

    return finish(
        retain(result._history),
        retain(result._live),
        recipes,
        result._levels,
        result._options.copy(),
        {name: result._schema[name] for name in recipes},
        dict(result._policy, ensemble=False),
        legacy=result._legacy,
        failures=failures,
        objective=result._objective,
        rules=result._rules,
        short=result._short,
    )
