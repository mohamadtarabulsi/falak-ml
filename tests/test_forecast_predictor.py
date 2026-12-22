# SPDX-License-Identifier: SUL-1.0
"""End-to-end tests for saved model selection and forecasting."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("sklearn")


def _data(size=78):
    """Returns two series with unequal training spans and a common end."""
    index = np.arange(size)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": key,
                    "ds": pd.date_range("2024-01-01", periods=size),
                    "y": (i + 2) * np.sin(index / 4) + index / 10,
                }
            ).iloc[i * 7 :]
            for i, key in enumerate(("a", "b"))
        ],
        ignore_index=True,
    )


def _split():
    data = _data()
    cutoff = data.ds.max() - pd.Timedelta(5, unit="D")
    return data[data.ds < cutoff], data[data.ds >= cutoff]


def _single():
    return {"linear": forecast.regression()}


def test_selection_matches_saved_members_and_future_observations(tmp_path):
    """Rebuilds forecasts from individual members and frozen blend votes."""
    train, obs = _split()
    model = forecast.Predictor(3, metric="mae", direction_penalty=2)
    assert model.fit(train, windows=2) is model
    names = ("ridge", "extra_trees", "naive", "seasonal", "ensemble")
    assert model.model_names == names
    assert model.search_report is None
    assert model.origin == obs.ds.min()
    assert sum(model.weights.values()) == pytest.approx(1)
    expected = sum(
        weight * model.predict(model=name).prediction
        for name, weight in model.weights.items()
    )
    np.testing.assert_allclose(model.predict().prediction, expected)
    validation = model.validation_predictions()
    assert len(validation) == 2 * 2 * 3 * 5
    validation["prediction"] = np.nan
    assert model.validation_predictions().prediction.notna().all()
    initial = model.leaderboard()
    actual = obs.groupby("unique_id").head(3)
    before = model.predict()
    scores = model.evaluate(actual.iloc[::-1])
    assert set(scores.model) == set(model.model_names)
    error = np.abs(before.prediction.to_numpy() - actual.y.to_numpy())
    assert scores.set_index("model").at["ensemble", "mae"] == pytest.approx(
        error.mean()
    )
    pd.testing.assert_frame_equal(before, model.predict())
    assert model.update(actual) is model
    path = tmp_path / "model.fv"
    model.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(restored.predict(), model.predict())
    pd.testing.assert_frame_equal(restored.leaderboard(), initial)
    pd.testing.assert_frame_equal(
        restored.validation_predictions(), model.validation_predictions()
    )
    assert model.weights == restored.weights
    assert model.origin == restored.origin
    assert restored.origin == actual.ds.max() + pd.Timedelta(1, unit="D")
    pd.testing.assert_frame_equal(
        restored.refit_full().predict(), model.refit_full().predict()
    )


@pytest.mark.parametrize("max_gap", [0, 1])
def test_update_says_which_rows_to_change(max_gap):
    train, new = _split()
    model = forecast.Predictor(3, max_gap=max_gap)
    model.fit(train, models=_single(), windows=2)
    whole = pd.concat([train, new])
    renamed = new.assign(unique_id=new["unique_id"].replace("b", "c"))
    cases = [
        (whole, "start at 2024-03-13 .* start at 2024-01-01 .*predict_panel"),
        (pd.concat([new, renamed.tail(5)]), "Unknown series: c. "),
    ]
    if not max_gap:
        late = new["ds"] > new["ds"].min()
        cases.append((new[late], "at 2024-03-14 .*Add the rows in between"))
        one = late | (new["unique_id"] == "a")
        cases.append((new[one], "rows of b start at 2024-03-14 .*in between"))
        cases.append((new[new["unique_id"] == "a"], "No rows for b. "))
    for rows, message in cases:
        with pytest.raises(ValueError, match=message):
            model.update(rows)
    # The advice for a complete table gives the forecast after an update.
    found = model.predict_panel(whole, models=["linear"])
    expected = model.update(new).predict(model="linear")
    np.testing.assert_array_equal(found["prediction"], expected["prediction"])


def test_update_is_contiguous_and_atomic():
    train, obs = _split()
    model = forecast.Predictor(3).fit(train, models=_single(), windows=2)
    independent = model.get_model("linear")
    new = obs.groupby("unique_id").head(1)
    independent.update(new)
    first = model.predict()
    assert model.origin == new.ds.min()
    for invalid in (
        train.tail(2),
        new.head(1),
        obs.groupby("unique_id").tail(1),
    ):
        with pytest.raises(ValueError):
            model.update(invalid)
        pd.testing.assert_frame_equal(model.predict(), first)
    model.update(new, refit=True)
    recipe = _single()["linear"]
    reference = forecast.fit_regression(
        pd.concat([train, new]), recipe, horizon=3, freq="D"
    )
    np.testing.assert_allclose(
        model.predict().prediction, reference.predict().prediction
    )


def test_replay_features_and_budget(tmp_path):
    """Forecast only with features released by each cutoff."""
    data = _data()
    data["zone"] = data["unique_id"] + "-zone"
    data["ads"] = data.ds.dt.day_of_week
    data["known_at"] = data.ds - pd.Timedelta(10, unit="D")
    data["sales"] = data["y"] + 2
    data["size"] = np.where(data.unique_id == "a", 11, 19)
    actual = data.groupby("unique_id").tail(3)
    train = data.drop(index=actual.index)
    model = forecast.Predictor(
        3,
        known=["ads"],
        past=["sales"],
        static=["size"],
        categorical=["zone"],
        metric="balanced",
    ).fit(train, windows=2, time_limit=120)
    path = tmp_path / "feature.fv"
    model.save(path)
    restored = forecast.Predictor.load(path)
    assert model.search_report == restored.search_report
    assert model.search_report.completed == 4
    future = actual[["unique_id", "ds", "ads", "known_at"]]
    pd.testing.assert_frame_equal(
        model.predict(future), restored.predict(future.iloc[::-1])
    )
    no_target = actual.drop(columns=["sales", "zone", "size"])
    scores = restored.evaluate(no_target)
    assert set(scores.model) == set(model.model_names)
    with pytest.raises(ValueError):
        restored.predict(future.assign(known_at=actual.ds))
    pd.testing.assert_frame_equal(
        model.update(actual, refit=True).make_future_dataframe(),
        restored.update(actual).refit_full().make_future_dataframe(),
    )


def test_rejections_leave_previous_fit_usable():
    train, obs = _split()
    model = forecast.Predictor(3)
    with pytest.raises(ValueError, match="fit"):
        model.predict()
    model.fit(train, models=_single())
    before = model.predict()
    with pytest.raises(TypeError, match="keyword"):
        model.fit(train, models={"test": abs})
    with pytest.raises(ValueError):
        model.fit(train, models=_single(), ensemble_size=0)
    with pytest.raises(ValueError, match="Unknown"):
        model.predict(model="unknown")
    with pytest.raises(ValueError, match="Unknown"):
        model.get_model("ensemble")
    with pytest.raises(ValueError, match="boolean"):
        model.update(obs, refit=1)
    with pytest.raises(ValueError, match="future"):
        model.evaluate(obs)
    pd.testing.assert_frame_equal(before, model.predict())


def test_archive_checks(tmp_path):
    train, _ = _split()
    model = forecast.Predictor(2).fit(train, models=_single())
    source = tmp_path / "original.fv"
    model.save(source)
    with zipfile.ZipFile(source) as archive:
        manifest = archive.read("predictor.json")
        member = archive.read("0.model")
    broken = tmp_path / "bad.fv"
    broken.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        forecast.Predictor.load(broken)
    for change in (
        {"format": "wrong"},
        {"recipes": [["", {}]]},
        {"counts": {"other": 1}},
        {"counts": {"linear": -1}},
        {"history": {"columns": []}},
    ):
        with zipfile.ZipFile(broken, "w") as archive:
            payload = json.loads(manifest)
            payload.update(change)
            archive.writestr("predictor.json", json.dumps(payload))
            archive.writestr("0.model", member)
        with pytest.raises(ValueError):
            forecast.Predictor.load(broken)
