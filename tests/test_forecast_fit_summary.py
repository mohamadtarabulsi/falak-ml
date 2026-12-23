# SPDX-License-Identifier: SUL-1.0
"""Check the model, score and runtime inventory against the fitted predictor."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("sklearn")

_TIMES = ["validation_seconds", "refit_seconds", "calibration_seconds"]


def _history(n=65):
    return pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2025-01-01", periods=n),
            "y": np.sin(np.arange(n)) + np.arange(n) / 7,
        }
    )


@pytest.fixture(scope="module", name="trained")
def _trained():
    return forecast.Predictor(2).fit(
        _history(), windows=2, calibration_windows=2
    )


def test_summary_measures_members_and_follows_leaderboard(trained, tmp_path):
    summary = trained.fit_summary()
    board = trained.leaderboard()
    pd.testing.assert_frame_equal(summary[board.columns], board)
    entries = summary.set_index("model")
    for name, weight in trained.weights.items():
        assert entries.at[name, "weight"] == weight
        local = name in ("naive", "seasonal")
        strategy = "local" if local else "recursive"
        assert entries.at[name, "strategy"] == strategy
        durations = entries.loc[name, _TIMES].to_numpy(float)
        assert np.isfinite(durations).all() and (durations >= 0).all()
    # The history grows, so both models learn changes.
    ridge = "StandardScaler + Ridge on changes"
    assert entries.at["ridge", "estimator"] == ridge
    trees = "ExtraTreesRegressor on changes"
    assert entries.at["extra_trees", "estimator"] == trees
    assert entries.loc["ensemble", _TIMES + ["weight"]].isna().all()
    path = tmp_path / "models.zip"
    trained.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(restored.fit_summary(), summary)
    summary.loc[:, "weight"] = 0.0
    assert trained.fit_summary()["weight"].sum() == pytest.approx(1.0)


def test_summary_omits_unfinished_models_and_unmeasured_stages():
    with pytest.warns(UserWarning, match="Not tried: naive, seasonal, extra"):
        model = forecast.Predictor(2).fit(
            _history(), windows=1, time_limit=1e-12
        )
    summary = model.fit_summary().set_index("model")
    assert set(summary.index) == {"ridge", "ensemble"}
    assert summary.at["ridge", "weight"] == 1
    assert summary["calibration_seconds"].isna().all()
    assert summary.at["ridge", "refit_seconds"] >= 0


def _change_times(trained, tmp_path, change):
    source = tmp_path / "before.zip"
    target = tmp_path / "after.zip"
    trained.save(source)
    with (
        zipfile.ZipFile(source) as archive,
        zipfile.ZipFile(target, "w") as copy,
    ):
        for name in archive.namelist():
            raw = archive.read(name)
            if name == "predictor.json":
                data = json.loads(raw)
                change(data)
                raw = json.dumps(data).encode()
            copy.writestr(name, raw)
    return forecast.Predictor.load(target)


def test_legacy_predictor_has_unknown_times(trained, tmp_path):
    model = _change_times(trained, tmp_path, lambda data: data.pop("timings"))
    assert model.fit_summary()[_TIMES].isna().all().all()
    pd.testing.assert_frame_equal(model.leaderboard(), trained.leaderboard())


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["timings"].pop("ridge"),
        lambda d: d["timings"]["ridge"].pop("calibration_seconds"),
        lambda d: d["timings"]["ridge"].update(validation_seconds=-1),
        lambda d: d["timings"]["ridge"].update(refit_seconds=True),
        lambda d: d["timings"]["ridge"].update(refit_seconds="0"),
        lambda d: d["timings"]["ridge"].update(refit_seconds=np.inf),
    ],
)
def test_reject_invalid_timings(trained, tmp_path, change):
    with pytest.raises(ValueError, match="timing"):
        _change_times(trained, tmp_path, change)
