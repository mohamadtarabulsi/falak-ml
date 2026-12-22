# SPDX-License-Identifier: SUL-1.0
"""Keep multiseries fits intact throughout the predictor lifecycle."""

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml import forecast


def _rows(n=56):
    time = np.arange(n, dtype=float)
    wave = np.sin(time / 4) + np.cos(time * 0.7)
    return pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], n),
            "ds": np.tile(pd.date_range("2025-01-01", periods=n, tz="UTC"), 2),
            "y": np.concatenate([wave, np.roll(wave, 1) + time * 0.1]),
        }
    )


def _compare(rows, model, results):
    future = results[["unique_id", "ds"]]
    observed = rows.assign(ds=rows.ds.dt.tz_localize(None))
    actual = model(observed, future, freq="D")
    np.testing.assert_allclose(results.prediction, actual.prediction)


@pytest.mark.parametrize(
    "recipe",
    [
        forecast.varima(order=(2, 1, 0), alpha=0.02, constant=False),
        forecast.direction_model(lags=(1, 2), windows=(3,), calendar=False),
    ],
)
def test_joint_lifecycle(tmp_path, recipe):
    rows = _rows()
    last = rows.ds >= rows.ds.max() - pd.Timedelta(days=1)
    train = rows.loc[~last].reset_index(drop=True)
    predictor = forecast.Predictor(2).fit(
        train,
        {"pooled": recipe, "baseline": forecast.model("naive")},
        windows=2,
    )
    folds = predictor.validation_predictions()
    selected = folds[folds.model == "pooled"]
    assert len(selected) == 8
    for origin, predictions in selected.groupby("origin"):
        prefix = train.loc[
            train.ds < pd.to_datetime(origin, utc=True)
        ].reset_index(drop=True)
        _compare(prefix, recipe, predictions.reset_index(drop=True))
    _compare(train, recipe, predictor.predict(model="pooled"))
    summary = predictor.fit_summary().set_index("model")
    assert summary.at["pooled", "strategy"] == "joint"
    path = tmp_path / "predictor"
    predictor.save(path)
    restored = forecast.Predictor.load(path)
    restored.update(rows.loc[last])
    _compare(rows, recipe, restored.predict(model="pooled"))
    restored.refit_full()
    _compare(rows, recipe, restored.predict(model="pooled"))


def test_requires_shared_calendar():
    rows = _rows().iloc[1:]
    with pytest.raises(ValueError, match="dense calendar"):
        forecast.Predictor(2).fit_single(rows, forecast.varima())


def test_single_series_rejected():
    rows = _rows().query("unique_id == 'a'")
    with pytest.raises(ValueError, match="two series"):
        forecast.Predictor(2).fit_single(rows, forecast.varima())


def test_direction_short_history():
    with pytest.raises(ValueError, match="Insufficient history"):
        forecast.Predictor(2).fit_single(_rows(7), forecast.direction_model())


@pytest.mark.parametrize(
    "recipe",
    [
        forecast.direction_model(
            estimator(n_estimators=9, random_state=0, max_depth=2)
        )
        for estimator in (
            ensemble.RandomForestClassifier,
            ensemble.ExtraTreesClassifier,
        )
    ],
)
def test_settings_without_a_data_format_use_object_files(tmp_path, recipe):
    predictor = forecast.Predictor(2).fit_single(_rows(), recipe)
    path = tmp_path / "predictor.fv"
    with pytest.raises((TypeError, ValueError)):
        predictor.save(path, data_only=True)
    assert not path.exists()
    predictor.save(path)
    loaded = forecast.Predictor.load(path, trusted=True)
    pd.testing.assert_frame_equal(loaded.predict(), predictor.predict())


def test_sample_paths_are_not_point_forecasts():
    paths = forecast.varima_samples(num_samples=5)
    with pytest.raises(ValueError, match="one prediction"):
        forecast.Predictor(2).fit(_rows(), {"paths": paths}, windows=1)


def test_one_late_label_extends_every_series_bridge():
    rows = _rows()
    origin = rows.ds.max() - pd.Timedelta(days=3)
    late = (rows.unique_id == "a") & (rows.ds == origin - pd.Timedelta(days=2))
    rows["available_at"] = rows.ds.mask(late, origin)
    model = forecast.varima(order=(2, 0, 0))

    def validate(history):
        predictor = forecast.Predictor(2).fit(
            history, {"vector": model}, cutoffs=[origin]
        )
        return predictor.validation_predictions().query("model == 'vector'")

    result = validate(rows)
    assert len(result) == 4
    assert set(result.bridge) == {2}
    changed = rows.copy()
    changed.loc[late, "y"] = 10_000.0
    np.testing.assert_allclose(result.prediction, validate(changed).prediction)
    stop = origin - pd.Timedelta(days=2)
    observed = rows.loc[rows.ds < stop, ["unique_id", "ds", "y"]]
    bridge = rows.loc[
        (rows.ds >= stop) & (rows.ds < origin + pd.Timedelta(days=2)),
        ["unique_id", "ds"],
    ]
    direct = model(observed, bridge, freq="D")
    np.testing.assert_allclose(
        result.prediction, direct.loc[direct.ds >= origin, "prediction"]
    )


def test_reject_disjoint_validation_origins():
    cutoffs = pd.DataFrame(
        {"unique_id": ["a", "b"], "origin": ["2025-02-10", "2025-02-11"]}
    )
    with pytest.raises(ValueError, match="common validation origins"):
        forecast.Predictor(2).fit(
            _rows(), {"vector": forecast.varima()}, cutoffs=cutoffs
        )


def test_subsetting_cannot_replace_joint_model_with_univariate_fit():
    predictor = forecast.Predictor(2).fit_single(_rows(), forecast.varima())
    with pytest.raises(ValueError, match="all series"):
        predictor._state.subset(["a"])  # pylint: disable=protected-access


def test_joint_transfer_on_new_series():
    predictor = forecast.Predictor(2).fit_single(_rows(), forecast.varima())
    other = _rows(61)
    other["unique_id"] = "new-" + other["unique_id"]
    _compare(other, forecast.varima(), predictor.transfer(other).predict())


def _staggered(known):
    """Ends the first series two dates before the remaining pair."""
    rows = _rows()
    other = rows.loc[rows.unique_id == "b"]
    cutoff = rows.ds.max() - pd.Timedelta(days=2)
    third = other.assign(unique_id="c", y=np.sin(other.y) - 1)
    frame = pd.concat(
        [rows[(rows.unique_id == "b") | (rows.ds <= cutoff)], third],
        ignore_index=True,
    )
    if known:
        frame["price"] = 5 + np.cos(frame.ds.dt.day)
        frame["known_at"] = "2024-12-01"
    return frame


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize(
    "model", [forecast.varima(), forecast.direction_model(lags=(1, 2))]
)
def test_staggered_joint_donors(tmp_path, known, model):
    """Uses the full panel at forecast time but returns each ID only once."""
    rows = _staggered(known)
    columns = ["price"] if known else []
    template = forecast.Predictor(3, known=columns)
    fit = forecast.StaggeredPredictor(template).fit_single(rows, model)
    future = fit.make_future_dataframe()
    assert future.unique_id.tolist() == list("aaabbbccc")
    if known:
        future["price"] = 5 + np.cos(future.ds.dt.day)
        future["known_at"] = "2024-12-01"
    result = fit.predict(future.sample(frac=1, random_state=1))
    assert len(result) == 9
    first = rows.ds.max() - pd.Timedelta(days=1)
    direct = template.fit_single(rows[rows.ds < first], model)
    grid = direct.make_future_dataframe()
    if known:
        grid["price"] = 5 + np.cos(grid.ds.dt.day)
        grid["known_at"] = "2024-12-01"
    expected = direct.predict(grid)
    pd.testing.assert_frame_equal(result.iloc[:3], expected.iloc[:3])
    path = tmp_path / "joint"
    fit.save(path)
    loaded = forecast.StaggeredPredictor.load(path)
    pd.testing.assert_frame_equal(loaded.predict(future), result)
    if not known:
        pd.testing.assert_frame_equal(loaded.predict(), result)


@pytest.mark.parametrize("late", ["inside", "outside"])
def test_joint_donor_requires_timely_plans(late):
    rows = _staggered(True)
    early = rows[rows.unique_id == "a"].ds.max() + pd.Timedelta(days=1)
    history = (rows.unique_id == "b") & (rows.ds == early)
    if late == "inside":
        rows.loc[history, "known_at"] = early.date().isoformat()
    template = forecast.Predictor(3, known=["price"])
    fit = forecast.StaggeredPredictor(template).fit_single(
        rows, forecast.varima()
    )
    future = fit.make_future_dataframe().assign(price=2, known_at="2024-12-01")
    if late == "outside":
        future.loc[3, "known_at"] = early.date().isoformat()
    with pytest.raises(ValueError, match="known_at"):
        fit.predict(future)


@pytest.mark.parametrize("seed", [0, 2, 8])
def test_importance_changes_only_selected_inputs(seed):
    """Replays a single series' loss with unmodified peer plans."""
    rows = _rows()
    rows["price"] = 2.0 + np.sin(np.arange(len(rows)) * 0.27)
    rows["known_at"] = "2024-10-01"
    early = rows.ds <= rows.ds.max() - pd.Timedelta(days=3)
    train, test = rows.loc[early], rows.loc[~early]
    predictor = forecast.Predictor(3, known=["price"], metric="mae").fit_single(
        train, forecast.varima()
    )
    future = test.drop(columns="y")
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    selected = rng.choice(["a", "b"], 1, replace=False)
    mask = test.unique_id.isin(selected)

    def loss(plan):
        result = predictor.predict(plan)
        points = result.loc[result.unique_id.isin(selected), "prediction"]
        return np.abs(points.to_numpy() - test.loc[mask, "y"].to_numpy()).mean()

    changes = future.copy()
    changes.loc[mask, "price"] = train.price.median()
    report = predictor.feature_importance(
        test.iloc[::-1], seed=seed, method="replacement", subsample_size=1
    ).iloc[0]
    assert report.n_series == 1
    assert report.n_values == report.n_rows == 3
    assert report.baseline == pytest.approx(loss(future))
    assert report.perturbed == pytest.approx(loss(changes))
