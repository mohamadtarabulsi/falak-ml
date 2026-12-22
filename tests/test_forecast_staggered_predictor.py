# SPDX-License-Identifier: SUL-1.0
"""Selection and forecasting at different issue dates within one panel."""

import contextlib
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _budget

pytest.importorskip("sklearn")


def _data():
    parts = []
    for key, start, stop in [(11, 2, 42), (22, 0, 42), (33, 0, 47)]:
        time = np.arange(start, stop)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": key,
                    "ds": pd.date_range("2025-02-01", periods=stop)[start:],
                    "y": key * np.sin(time / 5) + time,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _fit(data, *, pool=True, calibration_windows=0, **options):
    template = forecast.Predictor(2, **options)
    model = forecast.StaggeredPredictor(template, pool=pool)
    return model.fit(
        data,
        {"r": forecast.regression(strategy="stacked")},
        windows=1,
        calibration_windows=calibration_windows,
    )


@pytest.mark.parametrize("pool", [True, False])
def test_matches_separate_forecasts(tmp_path, pool):
    data = _data()
    fit = _fit(data.sample(frac=1, random_state=20), pool=pool)
    point = fit.predict()
    assert len(point) == 6
    assert point["origin"].nunique() == 2
    assert not point.duplicated(["unique_id", "ds"]).any()
    pd.testing.assert_frame_equal(
        point[["unique_id", "ds"]], fit.make_future_dataframe()
    )
    for origin, forecast_rows in point.groupby("origin"):
        ids = forecast_rows["unique_id"].tolist()
        rows = data.loc[data["ds"].lt(origin.tz_localize(None))]
        if not pool or ids == ["33", "33"]:
            rows = rows.loc[rows["unique_id"].astype(str).isin(ids)]
        expected = (
            forecast.Predictor(2)
            .fit(
                rows, {"r": forecast.regression(strategy="stacked")}, windows=1
            )
            .predict()
        )
        pd.testing.assert_frame_equal(
            forecast_rows.reset_index(drop=True),
            expected.loc[expected["unique_id"].isin(ids)].reset_index(
                drop=True
            ),
        )
    sizes = fit.fit_summary().groupby("issue_at").first()
    assert sizes["n_targets"].tolist() == [2, 1]
    assert sizes["n_series"].tolist() == [3 if pool else 2, 1]
    assert fit.leaderboard()["issue_at"].nunique() == 2
    assert fit.validation_predictions()["issue_at"].nunique() == 2
    path = tmp_path / "forecast"
    fit.save(path)
    restored = forecast.StaggeredPredictor.load(path)
    pd.testing.assert_frame_equal(restored.predict(), point)


def test_future_observations_never_reach_earlier_selection_or_bounds():
    data = _data()
    fit = _fit(data, calibration_windows=4)
    early = data.loc[data["unique_id"].eq(11), "ds"].max()
    data.loc[data["ds"].gt(early), "y"] += 50_000
    other = _fit(data, calibration_windows=4)
    for method, kwargs in [
        ("predict", {"model": "r"}),
        ("predict_intervals", {"level": 0.5}),
        ("predict_quantiles", {"quantiles": (0.25, 0.75)}),
    ]:
        left = getattr(fit, method)(**kwargs)
        right = getattr(other, method)(**kwargs)
        earlier = left["unique_id"].ne("33")
        pd.testing.assert_frame_equal(left[earlier], right[earlier])
        assert not left[~earlier].equals(right[~earlier])


def test_release_deadlines_and_recovery():
    data = _data()
    data["available_at"] = data["ds"]
    first_end = data.loc[data["unique_id"].eq(11), "ds"].max()
    blocked = data["unique_id"].eq(33) & data["ds"].eq(first_end)
    data.loc[blocked, "available_at"] += pd.Timedelta(1, "D")
    fit = _fit(data)
    assert fit.fit_summary()["n_series"].max() == 2
    original = fit.predict()
    data.loc[data["ds"].eq(first_end), "available_at"] += pd.Timedelta(1, "D")
    with pytest.raises(ValueError, match="available"):
        fit.fit(data)
    pd.testing.assert_frame_equal(fit.predict(), original)


def test_future_checked_per_group_and_restored(tmp_path):
    data = _data()
    data["price"] = np.arange(len(data)) % 5
    data["known_at"] = data["ds"].min() - pd.Timedelta(7, "D")
    data["market"] = np.where(data["unique_id"].eq(33), "A", "B")
    data["weight"] = 1 + np.arange(len(data)) % 3
    roles = dict(
        known=["price"], categorical=["market"], sample_weight="weight"
    )
    fit = _fit(data, **roles)
    future = fit.make_future_dataframe()
    future["price"] = 4
    future["known_at"] = future.groupby("unique_id")["ds"].transform(
        "min"
    ) - pd.Timedelta(1, "h")
    point = fit.predict(future)
    path = tmp_path / "trained"
    fit.save(path)
    restored = forecast.StaggeredPredictor.load(path)
    future["unique_id"] = future["unique_id"].astype(int)
    pd.testing.assert_frame_equal(
        restored.predict(future.sample(frac=1, random_state=1)), point
    )
    with pytest.raises(ValueError, match="No row for "):
        fit.predict(future.iloc[2:])
    future.loc[0, "known_at"] = future.loc[0, "ds"]
    with pytest.raises(ValueError, match="known_at|published|known"):
        fit.predict(future)
    data.loc[0, "known_at"] = data["ds"].max()
    with pytest.raises(ValueError, match="known_at"):
        _fit(data, **roles)


def test_invalid_arguments():
    with pytest.raises(TypeError, match="template"):
        forecast.StaggeredPredictor(None)
    with pytest.raises(TypeError, match="boolean"):
        forecast.StaggeredPredictor(forecast.Predictor(1), pool=1)
    with pytest.raises(ValueError, match="Call fit"):
        forecast.StaggeredPredictor(forecast.Predictor(1)).predict()


def test_blocks_late_donor_features_and_short_series():
    data = _data()
    data["price"] = 1
    data["known_at"] = data["ds"].min()
    first_end = data.loc[data["unique_id"].eq(11), "ds"].max()
    blocked = data["unique_id"].eq(33) & data["ds"].eq(first_end)
    data.loc[blocked, "known_at"] = first_end + pd.Timedelta(1, "D")
    fit = _fit(data, known=["price"])
    assert fit.fit_summary()["n_series"].max() == 2
    sliced = data.loc[data["unique_id"].ne(33) | data["ds"].gt("2025-02-12")]
    fit = _fit(sliced.drop(columns=["price", "known_at"]))
    assert fit.fit_summary()["n_series"].max() == 2


def test_damaged_archive(tmp_path, monkeypatch):
    fit = _fit(_data())
    path = tmp_path / "forecast"
    fit.save(path)
    with zipfile.ZipFile(path) as bundle:
        contents = {name: bundle.read(name) for name in bundle.namelist()}
    metadata = json.loads(contents.pop("manifest.json"))
    for values in (
        {"format": "bad"},
        {"targets": [["11"], ["11"]]},
        {"targets": [["11", "22"], ["34"]]},
        {"pool": False},
    ):
        with zipfile.ZipFile(path, "w") as bundle:
            bundle.writestr("manifest.json", json.dumps(metadata | values))
            for name, content in contents.items():
                bundle.writestr(name, content)
        with pytest.raises(ValueError, match="Invalid staggered"):
            forecast.StaggeredPredictor.load(path)
    block = bytearray(path.read_bytes())
    # One wrong byte asks for ZIP version 8.4 to unpack the last entry.
    block[block.rindex(b"PK\x01\x02") + 6] = 84
    path.write_bytes(block)
    with pytest.raises(ValueError, match="Invalid staggered"):
        forecast.StaggeredPredictor.load(path)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("manifest.json", b"{}")
    with pytest.raises(ValueError, match="compression"):
        forecast.StaggeredPredictor.load(path)
    monkeypatch.setattr("falak_ml.forecast._staggered_archive._LIMIT", 1)
    with pytest.raises(ValueError, match="exceeds"):
        forecast.StaggeredPredictor.load(path)
    old = path.read_bytes()
    with pytest.raises(ValueError, match="exceeds"):
        fit.save(path, data_only=True)
    assert path.read_bytes() == old


def test_rejects_mixed_settings(tmp_path):
    path = tmp_path / "earlier"
    second = tmp_path / "other"
    _fit(_data()).save(path)
    _fit(_data(), metric="mae").save(second)
    with zipfile.ZipFile(path) as bundle:
        manifest = bundle.read("manifest.json")
        first = bundle.read("0.predictor")
    with zipfile.ZipFile(second) as bundle:
        last = bundle.read("1.predictor")
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr("manifest.json", manifest)
        bundle.writestr("0.predictor", first)
        bundle.writestr("1.predictor", last)
    with pytest.raises(ValueError, match="settings"):
        forecast.StaggeredPredictor.load(path)


@pytest.mark.parametrize("metric", ["mase", "rmsse"])
def test_reopens_with_the_scales_of_each_group(tmp_path, metric):
    fit = _fit(_data(), metric=metric, calibration_windows=2)
    path = tmp_path / "scaled"
    fit.save(path, data_only=True)
    restored = forecast.StaggeredPredictor.load(path)
    pd.testing.assert_frame_equal(restored.leaderboard(), fit.leaderboard())
    ranges = [
        predictor.predict_intervals(level=0.5, by=())
        for predictor in (fit, restored)
    ]
    pd.testing.assert_frame_equal(*ranges)
    # The later group holds only the series that ran for five more days.
    alone = forecast.Predictor(2, metric=metric).fit(
        _data().query("unique_id == 33"),
        {"r": forecast.regression(strategy="stacked")},
        windows=1,
        calibration_windows=2,
    )
    score = restored.leaderboard().groupby("issue_at")[metric].first()
    assert score.iloc[1] == alone.leaderboard()[metric].iloc[0]


@pytest.mark.parametrize(
    "limit, tried",
    [(6, [2, 2, 2]), (8, [3, 3, 2]), (1, [1, 1, 1]), (99, [4] * 3)],
)
def test_groups_share_the_time_limit(monkeypatch, limit, tried):
    """Each model takes one second, and later dates share what is left."""
    clock = [0]
    monkeypatch.setattr(_budget, "perf_counter", lambda: clock[0])

    def slow(history, future, *, freq):
        assert freq == "D" and len(history)
        clock[0] += 1
        return future[["unique_id", "ds"]].assign(prediction=0.0)

    data = _data()
    data = data[(data["unique_id"] != 22) | (data["ds"] < "2025-03-10")]
    model = forecast.StaggeredPredictor(forecast.Predictor(2))
    warned = contextlib.nullcontext()
    if limit < 99:
        warned = pytest.warns(UserWarning, match="Not tried: .*d")
    with warned:
        model.fit(
            data, dict.fromkeys("abcd", slow), windows=1, time_limit=limit
        )
    counts = model.leaderboard().groupby("issue_at")["model"].nunique() - 1
    assert counts.tolist() == tried
    assert clock == [sum(tried)]


@pytest.mark.parametrize("network", [False, True])
def test_forecast_only_active_ids_for_each_member(tmp_path, network):
    models = {
        "weekly": forecast.model("seasonal", period=7),
        "ridge": forecast.regression(),
    }
    if network:
        pytest.importorskip("torch")
        models["network"] = forecast.neural(
            context=5, hidden_size=4, epochs=1, seed=42
        )
    data = _data()
    predictor = forecast.StaggeredPredictor(forecast.Predictor(2))
    predictor.fit(data, models, windows=2, calibration_windows=5)
    path = tmp_path / "staggered"
    predictor.save(path)
    restored = forecast.StaggeredPredictor.load(path)
    expected = predictor.make_future_dataframe()
    assert len(expected) == 6
    assert expected["ds"].nunique() == 4
    for member in [*models, "ensemble"]:
        forecasts = restored.predict(model=member)
        pd.testing.assert_frame_equal(
            forecasts, predictor.predict(model=member)
        )
        pd.testing.assert_frame_equal(
            forecasts[["unique_id", "ds"]], expected[["unique_id", "ds"]]
        )
        assert not forecasts.duplicated(["unique_id", "ds"]).any()
    weekly = restored.predict(model="weekly")
    for key, frame in data.groupby("unique_id"):
        np.testing.assert_allclose(
            weekly.loc[weekly["unique_id"].eq(str(key)), "prediction"],
            frame["y"].iloc[-7:-5],
        )
    pd.testing.assert_frame_equal(
        restored.predict_intervals(level=0.6),
        predictor.predict_intervals(level=0.6),
    )
