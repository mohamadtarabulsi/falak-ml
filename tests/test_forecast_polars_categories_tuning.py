# SPDX-License-Identifier: SUL-1.0
"""Tune Polars regressions that share categorical inputs."""

import pytest
from sklearn.linear_model import Ridge

from falak_ml import forecast

pl = pytest.importorskip("polars")
testing = pytest.importorskip("polars.testing")

_KEYS = ["origin", "model", "unique_id", "ds"]
_MODELS = {"ridge": Ridge(alpha=0.1), "strong": Ridge(alpha=40.0)}
_FIELDS = ("offer", "weather", "store")


def _rows(end=54):
    """A new offer appears at step 41, inside the validation windows."""
    return pl.DataFrame(
        [
            {
                "unique_id": key,
                "ds": step,
                "known_at": -1,
                "offer": (
                    "new" if step >= 41 else "sale" if step % 2 else "full"
                ),
                "price": 3.0 + step % 5,
                "weather": step % 3,
                "store": "city" if key == "a" else "town",
                "y": step / 7 + (step % 2) * 5 - step % 3 + (key == "a"),
            }
            for key in "ab"
            for step in range(end)
        ]
    )


def _options(**changes):
    options = {
        "freq": 1,
        "horizon": (1, 3),
        "known": ("offer",),
        "past": ("weather",),
        "static": ("store",),
        "categorical": _FIELDS,
        "lags": (1, 2),
    }
    options.update(changes)
    return options


def _future(result):
    """Repeats the latest offer over the requested dates."""
    keys = result.fitted.make_future_dataframe()
    return keys.with_columns(offer=pl.lit("new"), known_at=pl.lit(50))


@pytest.mark.parametrize("known", [("offer",), ("offer", "price")])
@pytest.mark.parametrize("refit", [True, False])
def test_matches_a_direct_comparison(known, refit):
    data, options = _rows(), _options(known=known)
    result = forecast.tune_polars(
        data.sample(fraction=1, shuffle=True, seed=2).lazy(),
        _MODELS,
        windows=5,
        refit=refit,
        **options,
    )
    expected = forecast.categorical_polars_cv(
        data,
        _MODELS,
        windows=5,
        refit=refit,
        include_reference=True,
        **options,
    )
    testing.assert_frame_equal(
        result.backtest.sort(_KEYS),
        expected.select(result.backtest.columns).sort(_KEYS),
    )
    fitted = forecast.fit_categorical_polars(
        data, {result.best_model: _MODELS[result.best_model]}, **options
    )
    assert result.fitted.categories == fitted.categories
    assert result.fitted.categories["offer"] == ("full", "new", "sale")
    future = _future(result).with_columns(price=pl.lit(4.0))
    testing.assert_frame_equal(
        result.fitted.predict(future), fitted.predict(future)
    )


def test_selection_cannot_see_labels_from_the_holdout():
    """Renaming a label that only the holdout contains changes no score."""
    data = _rows(end=50)
    renamed = data.with_columns(pl.col("offer").replace("new", "surprise"))
    first, second = (
        forecast.tune_polars(rows, _MODELS, windows=3, holdout=3, **_options())
        for rows in (data, renamed)
    )
    assert first.backtest["ds"].max() < 41
    testing.assert_frame_equal(first.leaderboard, second.leaderboard)
    testing.assert_frame_equal(first.holdout, second.holdout)
    assert "surprise" in second.fitted.categories["offer"]


def test_calibrates_and_saves_the_winner(tmp_path):
    result = forecast.tune_polars(
        _rows(), _MODELS, windows=3, holdout=4, **_options()
    )
    future = _future(result)
    before = result.calibrate(level=0.5)
    path = tmp_path / "sales.falak"
    result.fitted.save(path)
    restored = forecast.CategoricalPolars.load(path)
    testing.assert_frame_equal(
        restored.predict(future), result.fitted.predict(future)
    )
    assert before.predict(future)["lower"].is_not_null().all()

    # Advancing the deployed model leaves the holdout evidence in place.
    rows = _rows(end=57).filter(pl.col("ds") >= 54)
    result.fitted.update(rows)
    after = result.calibrate(level=0.5)
    testing.assert_frame_equal(after.predict(future), before.predict(future))


def test_adaptive_search_with_labels():
    pytest.importorskip("optuna")

    def suggest(trial):
        alpha = trial.suggest_float("alpha", 0.01, 50, log=True)
        lags = (1, 2) if trial.suggest_int("lags", 1, 2) == 1 else (1, 3)
        return Ridge(alpha=alpha), {"lags": lags}

    options = _options()
    del options["lags"]
    result = forecast.tune_polars(
        _rows(), suggest=suggest, trials=3, windows=2, **options
    )
    assert result.leaderboard.height == 3
    assert set(result.best_params) == {"alpha", "lags"}
    assert result.fitted.predict(_future(result)).height == 4


def test_auto_search_with_labels():
    result = forecast.auto_polars(
        _rows(),
        windows=2,
        families=("ridge", "extra_trees"),
        strategies=("direct",),
        **_options(),
    )
    assert result.leaderboard.height == 2
    assert result.fitted.predict(_future(result)).height == 4


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"categorical": "offer"}, "sequence of column names"),
        ({"categorical": ("price",)}, "distinct categorical covariates"),
        ({"categorical": ("offer", "offer")}, "distinct categorical"),
        ({"past": ("absent",), "categorical": ("absent",)}, "Missing categ"),
        ({"max_categories": 1}, "exceeds max_categories=1"),
        ({"categorical": ("offer",)}, "finite numeric values"),
    ],
)
def test_rejects_invalid_labels(changes, message):
    with pytest.raises(ValueError, match=message):
        forecast.tune_polars(_rows(), _MODELS, windows=2, **_options(**changes))


def test_a_known_label_without_publication_times_counts_as_planned():
    dated, plain = (
        forecast.tune_polars(rows, _MODELS, windows=2, **_options())
        for rows in (_rows(), _rows().drop("known_at"))
    )
    testing.assert_frame_equal(dated.leaderboard, plain.leaderboard)
