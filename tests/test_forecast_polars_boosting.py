# SPDX-License-Identifier: SUL-1.0
"""Check synchronized boosting against full independent Polars refits."""

import numpy as np
import pytest

from falak_ml.forecast import fit_polars, polars_cv
from falak_ml.forecast.polars_boosting import fit_polars_boosted_cv

pl = pytest.importorskip("polars")


def _data():
    """Return two differently scaled series with an integer calendar."""
    steps = np.arange(54)
    return pl.concat(
        [
            pl.DataFrame(
                {
                    "unique_id": [name] * len(steps),
                    "ds": steps,
                    "y": factor * (13 + steps % 7 + np.sin(steps / 3)),
                    "importance": 1.0 + steps % 3,
                    "promo": steps % 4,
                    "known_at": steps - 4,
                }
            )
            for name, factor in (("A", 1.0), ("B", 2.5))
        ]
    )


def _reference(engine, count):
    """Build a fresh estimator that trains every tree before predicting."""
    library = pytest.importorskip(engine)
    common = {
        "max_depth": 3,
        "learning_rate": 0.25,
        "n_estimators": count,
        "n_jobs": 1,
        "seed": 0,
    }
    if engine == "lightgbm":
        model = library.LGBMRegressor(
            **common, min_child_samples=2, num_leaves=8, verbosity=-1
        )
    else:
        model = library.XGBRegressor(**common, tree_method="hist")
    return {engine: model}


@pytest.mark.filterwarnings(
    "ignore:X does not have valid feature names, but LGBMRegressor:UserWarning"
)
@pytest.mark.parametrize("engine", ["lightgbm", "xgboost"])
@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_all_rounds_match_independent_full_fits(engine, strategy):
    """Verify every original-scale window and a separate final refit."""
    pytest.importorskip(engine)
    panel = _data()
    features = {
        "freq": 1,
        "horizon": [1, 3] if strategy == "direct" else 3,
        "strategy": strategy,
        "lags": [1, 2, 7],
        "differences": 1,
        "scale": True,
        "rolling": [4],
        "sample_weight": "importance",
    }
    folds = {"windows": 3, "step": 2}
    result = fit_polars_boosted_cv(
        panel.lazy(),
        engine,
        **folds,
        **features,
        rounds=4,
        patience=4,
        depth=3,
        learning_rate=0.25,
        fitted=True,
    )
    history = []
    for count in range(1, 5):
        reference = polars_cv(
            panel, _reference(engine, count), **features, **folds
        )
        expected = []
        for issue in reference["origin"].unique().sort():
            rows = reference.filter(pl.col("origin") == issue)
            expected.append(
                np.average(
                    np.abs(rows["prediction"] - rows["y"]),
                    weights=1.0 + rows["ds"].to_numpy() % 3,
                )
            )
        history.append(np.mean(expected))
        actual = result.folds.filter(pl.col("iteration") == count)
        np.testing.assert_allclose(actual["validation_mae"], expected)
        if count == result.best_iteration:
            reference = reference.sort("origin", "unique_id", "horizon")
            np.testing.assert_allclose(
                result.validation_predictions["prediction"],
                reference["prediction"],
            )
    np.testing.assert_allclose(result.history["validation_mae"], history)
    assert result.best_iteration == np.argmin(history) + 1
    assert result.fitted.fitted_values().height > 0
    final = fit_polars(
        panel, _reference(engine, result.best_iteration), **features
    )
    np.testing.assert_allclose(
        result.predict()["prediction"], final.predict()["prediction"]
    )


def test_unreleased_labels_do_not_change_scores_or_predictions():
    """A label published at the deployment origin cannot select a round."""
    pytest.importorskip("lightgbm")
    panel = _data().with_columns(available_at=pl.col("ds") + 1)
    changed = panel.with_columns(
        y=pl.when(pl.col("ds") == 53).then(1000000.0).otherwise(pl.col("y"))
    )
    settings = dict(
        windows=2, horizon=3, freq=1, rounds=4, lags=[2, 7], known=["promo"]
    )
    result = fit_polars_boosted_cv(panel, **settings)
    other = fit_polars_boosted_cv(changed, **settings)
    assert result.folds["validation_rows"].to_list() == [6, 4] * 4
    assert result.validation_predictions["available_at"].max() < 54
    assert result.history.equals(other.history)
    assert result.validation_predictions.equals(other.validation_predictions)
    plan = pl.DataFrame(
        {
            "ds": list(range(54, 57)) * 2,
            "unique_id": ["A"] * 3 + ["B"] * 3,
            "promo": [0, 1, 1] * 2,
            "known_at": [52] * 6,
        }
    )
    assert result.predict(plan).equals(other.predict(plan))
    with pytest.raises(ValueError, match="released|available|known"):
        result.predict(plan.with_columns(known_at=pl.lit(54)))


def test_patience_and_earliest_tie():
    """Keep the first round when a constant series admits no improvement."""
    pytest.importorskip("lightgbm")
    result = fit_polars_boosted_cv(
        _data().with_columns(y=pl.lit(3.0)),
        freq=1,
        windows=2,
        horizon=2,
        rounds=25,
        patience=2,
        direction=True,
    )
    assert result.best_iteration == 1
    assert result.history["iteration"].to_list() == [1, 2, 3]
    assert result.history["validation_miss_rate"].sum() == 0


def test_weighted_direction_cost():
    """Verify the weighted loss by hand for a sparse lead policy."""
    pytest.importorskip("lightgbm")
    result = fit_polars_boosted_cv(
        _data(),
        freq=1,
        horizon=3,
        windows=1,
        rounds=1,
        horizon_weight=[0, 1, 3],
        direction_penalty=5,
    )
    rows = result.validation_predictions
    assert rows["horizon"].to_list() == [2, 3, 2, 3]
    point, value, reference = (
        rows[key].to_numpy() for key in ("prediction", "actual", "reference")
    )
    wrong = np.sign(point - reference) != np.sign(value - reference)
    expected = np.average(
        np.abs(value - point) + 5 * wrong, weights=[1, 3, 1, 3]
    )
    assert result.history["validation_loss"][0] == pytest.approx(expected)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"windows": 80}, "timestamps"),
        ({"engine": "other"}, "lightgbm"),
        ({"patience": 0}, "patience"),
        ({"fit_kwargs": {}}, "fit_kwargs"),
        ({"horizon_weight": [1, 1]}, "horizon_weight"),
        ({"direction": True, "direction_penalty": 1}, "direction"),
    ],
)
def test_invalid_options(options, message):
    """Reject invalid controls before initializing optional engines."""
    with pytest.raises(ValueError, match=message):
        fit_polars_boosted_cv(_data(), freq=1, **{"windows": 1, **options})


def test_no_released_scoring_rows():
    """Reject a window whose entire evaluation label set is still pending."""
    pytest.importorskip("lightgbm")
    panel = _data().with_columns(available_at=pl.col("ds") + 1)
    with pytest.raises(ValueError, match="released positive-weight"):
        fit_polars_boosted_cv(panel, freq=1, windows=1, lags=[2], rounds=1)
