# SPDX-License-Identifier: SUL-1.0
"""Pooled models that learn the change since the last value."""

import dataclasses
import json
import types

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble
from sklearn import linear_model
from sklearn import neighbors
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml import forecast
from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _objective
from falak_ml.forecast import _predictor_models
from falak_ml.forecast import _target_change
from falak_ml.forecast import _target_choice
from falak_ml.forecast import _validation_runs
from falak_ml.forecast import persistence_schema


def _panel(slope, *, size=60, ids=8, seed=0, wander=1.0):
    """Draws monthly series that grow by a different amount each."""
    rng = np.random.default_rng(seed)
    steps = np.arange(size)
    frames = []
    for i in range(ids):
        noise = rng.normal(0, 2, size) + wander * rng.normal(size=size).cumsum()
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": f"s{i}",
                    "ds": pd.date_range("2015-01-01", periods=size, freq="MS"),
                    "y": 100 + slope * (i + 1) * steps + noise,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _targets(predictor):
    """Tells which pooled models of a predictor learn changes."""
    # pylint: disable-next=protected-access
    recipes = predictor._fit.recipes
    return {
        name: _target_change.applied(recipe)
        for name, recipe in recipes.items()
        if hasattr(recipe, "estimator")
    }


def _fit(data, *, horizon=3, **options):
    return forecast.Predictor(horizon, freq="MS").fit(data, **options)


def test_regressor_learns_changes_from_the_last_value():
    rng = np.random.default_rng(4)
    design = rng.normal(size=(80, 4))
    targets = design @ [0.2, 0.9, 0.1, 0.5] + rng.normal(size=80)
    weights = rng.uniform(0.1, 2, 80)
    ridge = linear_model.Ridge(alpha=0.3)
    before = design.copy()
    # Column 1 holds the last value and column 3 no value of the target.
    model = _target_change.Change(ridge, (1, 0, 2)).fit(
        design, targets, weights
    )
    last = design[:, 1]
    inputs = np.column_stack(
        [design[:, 0] - last, 0 * last, design[:, 2] - last, design[:, 3]]
    )
    manual = linear_model.Ridge(alpha=0.3).fit(inputs, targets - last, weights)
    np.testing.assert_allclose(
        model.predict(design), last + manual.predict(inputs), rtol=1e-12
    )
    np.testing.assert_array_equal(design, before)
    assert not hasattr(ridge, "coef_")


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_forecasts_move_with_the_level_of_every_past_value(strategy):
    # A shift of the whole history must shift the forecasts by the same
    # amount, or a lag or an average was left out of the differences.
    history = _panel(1.0, ids=3)
    model = _target_change.apply(
        forecast.regression(
            ensemble.ExtraTreesRegressor(20, random_state=0),
            strategy=strategy,
            lags=(3, 1, 12),
            windows=(4, 6),
            ewm=(0.3,),
            scale=False,
        )
    )
    fitted = forecast.fit_regression(history, model, horizon=3, freq="MS")
    base = fitted.predict(3)["prediction"]
    moved = history.assign(
        unique_id="new" + history["unique_id"], y=history["y"] + 4096.0
    )
    shifted = fitted.transfer(moved).predict(3)["prediction"]
    np.testing.assert_allclose(shifted, base + 4096.0, rtol=1e-9)


def test_only_models_with_the_last_value_can_learn_changes():
    ridge = linear_model.Ridge()
    usual = forecast.regression(ridge, lags=(1, 2))
    changed = _target_change.apply(usual)
    assert _target_change.undo(changed) == usual
    for model in (
        forecast.regression(ridge, lags=(2, 3)),
        forecast.lag_regression(ridge, lags=(1, 2)),
        forecast.model("naive"),
        changed,
    ):
        assert not _target_change.supported(model)
        with pytest.raises(ValueError, match="lag 1"):
            _target_change.apply(model)


def test_growing_series_use_changes_and_steady_series_keep_levels():
    # Ridge can write a change as the last value minus an older one.
    growing = _targets(_fit(_panel(2.0)))
    assert growing == {"ridge": False, "extra_trees": True}
    steady = _targets(_fit(_panel(0.0, wander=0.0)))
    assert steady == {"ridge": False, "extra_trees": False}


@pytest.mark.parametrize("preset", ["fast", "balanced"])
def test_presets_learn_changes_over_a_season(preset, monkeypatch):
    data = _panel(2.0, ids=2)
    monkeypatch.setattr(_target_choice, "Choice", None)
    with pytest.raises(TypeError):
        _fit(data)
    names = ["auto_theta"] if preset == "balanced" else []
    predictor = _fit(data, preset=preset, exclude=names)
    targets = _targets(predictor)
    assert targets and all(targets.values())
    recipes = predictor._fit.recipes  # pylint: disable=protected-access
    assert recipes["ridge"].change_step == 12


def test_presets_learn_levels_with_known_inputs():
    """A promotion explains the level, not the change from another one."""
    data = _panel(2.0, ids=2).assign(promo=1.0)
    predictor = forecast.Predictor(3, freq="MS", known=["promo"])
    choices = predictor.candidates(data, preset="medium_quality")
    assert choices["ridge"].change_step == 0
    assert choices["ridge"].spec.lags == (1, 2, 7, 12)


def test_earlier_changes_are_inputs():
    """A tree finds the change of a year ago, which no single lag shows."""
    model = forecast.regression(linear_model.Ridge(), lags=(1, 2, 4, 5))
    changed = _target_change.apply(model)
    assert changed.estimator.pairs == ((0, 1), (2, 3))
    old = _target_change.apply(model, pairs=False)
    assert old.estimator.pairs == ()
    design = np.array([[9.0, 7.0, 4.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    # pylint: disable-next=protected-access
    inputs, last = changed.estimator._relative(design)
    assert last == [9.0]
    np.testing.assert_array_equal(inputs[0, :4], [0, -2, -5, -8])
    np.testing.assert_array_equal(inputs[0, -2:], [2, 3])


@pytest.mark.parametrize("step, pairs", [(1, True), (12, True), (1, False)])
def test_saved_models_keep_their_change(step, pairs, tmp_path):
    """Opens files of this version and those of 0.7.0, which had no pairs."""
    data = _panel(2.0, ids=3)
    usual = forecast.regression(linear_model.Ridge(), lags=(1, 2, 12, 24))
    model = _target_change.apply(usual, step, pairs=pairs)
    fitted = forecast.fit_regression(data, model, freq="MS")
    forecast.save_regression(fitted, tmp_path / "model", data_only=True)
    opened = forecast.load_regression(tmp_path / "model")
    pd.testing.assert_frame_equal(fitted.predict(5), opened.predict(5))


def test_own_models_keep_levels():
    data = _panel(2.0, ids=3)
    predictor = forecast.Predictor(3, freq="MS")
    predictor.fit(data, predictor.candidates(data))
    assert _targets(predictor) == {"ridge": False, "extra_trees": False}


def test_change_lowers_the_error_on_later_dates():
    data = _panel(2.0, seed=3)
    last = data["ds"].unique()[-6]
    past, later = data[data["ds"] < last], data[data["ds"] >= last]
    chosen = _fit(past, horizon=6)
    usual = forecast.Predictor(6, freq="MS")
    usual.fit(past, usual.candidates(past))

    def error(model, name):
        rows = model.predict(model=name).merge(later, on=["unique_id", "ds"])
        assert len(rows) == len(later)
        return (rows["prediction"] - rows["y"]).abs().mean()

    assert error(chosen, "extra_trees") < 0.2 * error(usual, "extra_trees")


def test_validation_describes_the_deployed_target():
    data = _panel(2.0, ids=4)
    predictor = _fit(data)
    rows = predictor.validation_predictions()
    recipes = predictor._fit.recipes  # pylint: disable=protected-access
    again = forecast.Predictor(3, freq="MS").fit(data, recipes)
    pd.testing.assert_frame_equal(rows, again.validation_predictions())
    assert list(rows["model"].unique()) == [*recipes, "ensemble"]
    pd.testing.assert_frame_equal(predictor.predict(), again.predict())


@dataclasses.dataclass
class _Trial:
    """Issues forecasts with planned errors and records every request."""

    errors: dict
    calls: list = dataclasses.field(default_factory=list)
    failure: Exception | None = None

    def rows(self, lineup, dates, kind):
        changed = {
            name: _target_change.applied(model)
            for name, model in lineup.items()
        }
        self.calls.append((kind, changed))
        if self.failure is not None and any(changed.values()):
            raise self.failure
        return pd.DataFrame(
            [
                (name, "a", origin, origin, 1, 50.0, 100.0, 100.0 + error)
                for name in lineup
                for origin, error in zip(
                    pd.date_range("2024-01-01", periods=dates),
                    self.errors[name][changed[name]],
                )
            ],
            columns=[
                "model",
                "unique_id",
                "origin",
                "ds",
                "horizon",
                "reference",
                "actual",
                "prediction",
            ],
        )

    def choice(self, lineup, dates=3):
        """Runs the choice on the planned errors."""

        def replay(models, cutoffs):
            first = pd.Timestamp("2024-01-01")
            assert list(cutoffs.pairs) == [("a", first)]
            return self.rows(models, 1, "first")

        candidates = dict(lineup)
        choice = _target_choice.Choice(
            lambda models: self.rows(models, dates, "all"),
            replay,
            _objective.PredictorObjective(),
            candidates,
        )
        rows = choice(lineup)
        chosen = {
            name: _target_change.applied(model)
            for name, model in candidates.items()
        }
        return rows, chosen


def _ridge(**options):
    return forecast.regression(linear_model.Ridge(), **options)


def test_a_change_must_win_by_three_percent_over_all_dates():
    trial = _Trial(
        {
            "clear": ((10, 10, 10), (9, 10, 10)),
            "narrow": ((10, 10, 10), (9, 10, 10.2)),
            "late": ((10, 10, 10), (10, 1, 1)),
        }
    )
    lineup = {name: _ridge() for name in ("narrow", "clear", "late")}
    rows, chosen = trial.choice(lineup)
    assert chosen == {"narrow": False, "clear": True, "late": False}
    # Only models that win on the first date are tried on the others.
    assert trial.calls == [
        ("all", {"narrow": False, "clear": False, "late": False}),
        ("first", {"narrow": True, "clear": True, "late": True}),
        ("all", {"narrow": True, "clear": True}),
    ]
    assert list(rows["model"].unique()) == list(lineup)
    values = rows.groupby("model")["prediction"].apply(list)
    assert values["clear"] == [109, 110, 110]
    assert values["narrow"] == values["late"] == [110, 110, 110]
    assert rows.index.equals(pd.RangeIndex(9))


def test_choice_stops_early_without_a_promising_change():
    trial = _Trial({"worse": ((1, 1, 1), (2, 0, 0))})
    rows, chosen = trial.choice({"worse": _ridge()})
    assert not chosen["worse"] and len(trial.calls) == 2
    assert (rows["prediction"] == 101).all()
    # One date cannot show that a gain lasts, so nothing else is tried.
    trial = _Trial({"better": ((1,), (0,))})
    _, chosen = trial.choice({"better": _ridge()}, dates=1)
    assert not chosen["better"] and len(trial.calls) == 1
    # A model without the last value keeps its target.
    trial = _Trial({"seasonal": ((1, 1), (0, 0))})
    _, chosen = trial.choice({"seasonal": _ridge(lags=(2,))}, dates=2)
    assert not chosen["seasonal"] and len(trial.calls) == 1


@pytest.mark.parametrize(
    "failure",
    [
        errors.EstimatorFailure("fit", ValueError("no changes")),
        errors.Unfinished(1, 3),
    ],
)
def test_a_failed_change_leaves_the_working_model(failure):
    trial = _Trial({"ridge": ((1, 1), (0, 0))}, failure=failure)
    rows, chosen = trial.choice({"ridge": _ridge()}, dates=2)
    assert not chosen["ridge"] and (rows["prediction"] == 101).all()
    trial.failure = ValueError("no changes")
    with pytest.raises(ValueError, match="no changes"):
        trial.choice({"ridge": _ridge()}, dates=2)


def test_stages_and_single_windows_keep_levels():
    data = _panel(2.0, ids=3)
    assert _targets(_fit(data))["extra_trees"]
    assert not any(_targets(_fit(data, windows=1)).values())
    assert not any(_targets(_fit(data, windows=(2, 2))).values())


def test_time_of_both_targets_is_reported(monkeypatch):
    ticks = iter(range(10_000))
    clock = types.SimpleNamespace(perf_counter=lambda: next(ticks))
    monkeypatch.setattr(_validation_runs, "time", clock)
    predictor = _fit(_panel(2.0, ids=3))
    # pylint: disable-next=protected-access
    timings = predictor._fit.timings
    assert _targets(predictor)["extra_trees"]
    assert timings["extra_trees"]["validation_seconds"] == 3
    assert timings["naive"]["validation_seconds"] == 1


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
@pytest.mark.parametrize(
    "estimator",
    [
        linear_model.Ridge(),
        pipeline.make_pipeline(
            preprocessing.StandardScaler(), linear_model.Ridge()
        ),
        ensemble.ExtraTreesRegressor(5, random_state=0),
        ensemble.HistGradientBoostingRegressor(max_iter=5, random_state=0),
        neighbors.KNeighborsRegressor(),
    ],
    ids=lambda item: type(item).__name__,
)
def test_saved_model_forecasts_and_updates_like_the_original(
    tmp_path, estimator, strategy
):
    data = _panel(1.0, ids=3, size=40)
    cut = data["ds"].unique()[-2]
    past, new = data[data["ds"] < cut], data[data["ds"] >= cut]
    model = _target_change.apply(
        forecast.regression(estimator, strategy=strategy, windows=(3,))
    )
    fitted = forecast.fit_regression(past, model, horizon=2, freq="MS")
    path = tmp_path / "model"
    forecast.save_regression(fitted, path, data_only=True)
    loaded = forecast.load_regression(path)
    pd.testing.assert_frame_equal(loaded.predict(2), fitted.predict(2))
    pd.testing.assert_frame_equal(
        loaded.update(new).predict(2), fitted.update(new).predict(2)
    )
    again = tmp_path / "again"
    forecast.save_regression(loaded, again, data_only=True)
    pd.testing.assert_frame_equal(
        forecast.load_regression(again).predict(2), fitted.predict(2)
    )


def test_saved_differences_of_changes(tmp_path):
    data = _panel(1.0, ids=2)
    model = _target_change.apply(_ridge(lags=(1, 2)))
    fitted = forecast.fit_regression(
        data, forecast.transform(model, differences=(12,)), horizon=2, freq="MS"
    )
    path = tmp_path / "model"
    forecast.save_regression(fitted, path, data_only=True)
    pd.testing.assert_frame_equal(
        forecast.load_regression(path).predict(2), fitted.predict(2)
    )


def test_saved_predictor_keeps_its_targets(tmp_path):
    data = _panel(2.0, ids=4)
    predictor = _fit(data)
    path = tmp_path / "predictor"
    predictor.save(path, data_only=True)
    loaded = forecast.Predictor.load(path)
    assert _targets(loaded) == _targets(predictor)
    assert _targets(loaded)["extra_trees"]
    for name in predictor.model_names:
        pd.testing.assert_frame_equal(
            loaded.predict(model=name), predictor.predict(model=name)
        )
    # Training again on the same rows gives the same models.
    pd.testing.assert_frame_equal(
        loaded.refit_full().predict(), predictor.predict()
    )
    labels = predictor.fit_summary().set_index("model")["estimator"]
    assert labels["extra_trees"] == "ExtraTreesRegressor on changes"
    assert loaded.fit_summary()["estimator"].tolist() == labels.tolist()


def test_archive_rejects_conflicting_targets():
    usual = _ridge()
    changed = _target_change.apply(usual)
    info = _predictor_models.encode(changed)
    again = _predictor_models.decode(changed, json.loads(json.dumps(info)))
    assert _predictor_models.encode(again) == info
    for model, other in ((usual, changed), (changed, usual)):
        with pytest.raises(ValueError, match="Conflicting targets"):
            _predictor_models.decode(model, _predictor_models.encode(other))
    fitted = forecast.fit_regression(
        _panel(1.0, ids=2), changed, horizon=1, freq="MS"
    )
    data = json.loads(json.dumps(persistence_schema.describe(fitted)))
    assert persistence_schema.parse(data).changes
    with pytest.raises(ValueError, match="Invalid target"):
        persistence_schema.parse(data | {"changes": False})
    del data["changes"]
    assert not persistence_schema.parse(data).changes
