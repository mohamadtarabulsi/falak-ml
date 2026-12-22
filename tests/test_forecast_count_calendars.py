# SPDX-License-Identifier: SUL-1.0
"""Test pooled count distributions on panels with unequal start dates."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from falak_ml import forecast

_SERIES = {
    "first": [4, 3, 4, 5, 1],
    "middle": [21, 41, 8, 3, 4, 7, 1, 2, 3],
    "third": [3, 1, 7, 3, 2],
}


def _history():
    parts = [
        pd.DataFrame(
            dict(
                unique_id=name,
                ds=pd.date_range(end="2025-06-12", periods=len(values)),
                y=values,
            )
        )
        for name, values in _SERIES.items()
    ]
    return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=48)


def _options(name):
    # With a constant predictor, the fitted log rate is the log sample mean.
    options = dict(
        lags=(),
        windows=(),
        ewm=(),
        calendar=False,
        transforms={1: lambda history: np.ones(len(history))},
    )
    if name != "poisson":
        options["dispersion"] = 0
    return options


def _mean(lead):
    return np.mean(np.concatenate([y[lead:] for y in _SERIES.values()]))


@pytest.mark.parametrize("name", ["poisson", "negative_binomial", "hurdle"])
def test_marginals_use_older_labels_even_when_one_id_lacks_examples(name):
    """Each lead sees exactly the available series-specific training pairs."""
    levels = (0.1, 0.5, 0.95)
    model = getattr(forecast, name + "_quantiles")(levels, **_options(name))
    result = forecast.probabilistic(_history(), {name: model}, horizon=(1, 5))
    for lead in (1, 5):
        rows = result[result.horizon == lead]
        offset = int(name == "hurdle")
        expected = stats.poisson.ppf(rows["quantile"], _mean(lead) - offset)
        np.testing.assert_array_equal(rows.prediction, expected + offset)


@pytest.mark.parametrize("name", ["poisson", "negative_binomial", "hurdle"])
def test_recursive_counts_match_draws_from_pooled_one_step_law(name):
    """Reproduce individual draws across several IDs and forecast steps."""
    options = _options(name)
    model = getattr(forecast, name + "_samples")(samples=9, seed=31, **options)
    rows = forecast.probabilistic(_history(), {name: model}, horizon=3)
    rng = np.random.default_rng(31)
    offset = int(name == "hurdle")
    for lead in (1, 2, 3):
        block = rows[rows.horizon == lead].sort_values(["unique_id", "sample"])
        if offset:
            rng.random(len(block))
        draws = rng.poisson(_mean(1) - offset, len(block))
        np.testing.assert_array_equal(block.prediction, draws + offset)


@pytest.mark.parametrize("name", ["poisson", "negative_binomial", "hurdle"])
@pytest.mark.parametrize("kind", ["quantiles", "samples"])
def test_covariate_release_excludes_unpublished_values(name, kind):
    """An input published too late for every fit must have no effect."""
    data = _history()
    data["promo"] = data.ds.dt.day % 2
    data["observed"] = data.y * 2
    data["region"] = data.unique_id
    data["known_at"] = pd.Timestamp("2024-01-01")
    row = data.ds == data.ds.min() + pd.Timedelta(days=2)
    data.loc[row, "known_at"] = data.loc[row, "ds"]
    model = getattr(forecast, name + "_" + kind)(
        lags=(1,), windows=(), calendar=False
    )
    options = dict(
        models={name: model},
        horizon=2,
        windows=1,
        known=("promo",),
        past=("observed",),
        categorical=("region",),
    )
    original = forecast.probabilistic(data, **options)
    data.loc[row, "promo"] = 1000000
    changed = forecast.probabilistic(data, **options)
    pd.testing.assert_frame_equal(original, changed)
