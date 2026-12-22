# SPDX-License-Identifier: SUL-1.0
"""Test multistage ensembling and the separation between evaluation and fit."""

import json
import zipfile

import pandas as pd
import pytest

from falak_ml import forecast

dummy = pytest.importorskip("sklearn.dummy")


def _history():
    return pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=80),
            "y": list(range(75)) + [6, 9, 0, 20, 22],
        }
    )


def _fit(data):
    models = {
        name: forecast.regression(
            dummy.DummyRegressor(strategy="constant", constant=value),
            scale=False,
            lags=(1,),
            windows=(),
        )
        for name, value in (("low", 0), ("high", 12))
    }
    return forecast.Predictor(horizon=1, freq="D").fit(
        data,
        models,
        windows=(1, 1, 1),
        calibration_windows=2,
        ensemble_size=2,
    )


def test_frozen_previous_blend_competes_with_base_models():
    """Hand-compute two stages of voting, an unseen MAE and calibration."""
    data = _history()
    fitted = _fit(data)
    assert fitted.weights == {"low": 0.25, "high": 0.75}
    stages = fitted.ensemble_stages()
    assert stages.iloc[0]["counts"] == {"low": 1, "high": 1}
    assert stages.iloc[1]["prior_votes"] == [1]
    assert stages.iloc[1]["base_votes"] == {"high": 1}
    leaderboard = fitted.leaderboard().set_index("model")
    assert leaderboard.loc["ensemble", "mae"] == 9
    assert leaderboard.loc["low", "mae"] == 0
    assert list(fitted.validation_predictions().origin.unique()) == [
        data.ds.iloc[-3]
    ]
    assert list(fitted.calibration_predictions().origin.unique()) == list(
        data.ds.iloc[-2:]
    )

    changed = data.copy()
    changed.loc[77:, "y"] = 100
    other = _fit(changed)
    assert other.weights == fitted.weights
    pd.testing.assert_frame_equal(stages, other.ensemble_stages())
    stages.iloc[1]["prior_votes"].clear()
    assert fitted.ensemble_stages().iloc[1]["prior_votes"] == [1]


def test_overlapping_windows_do_not_cross_release_boundaries():
    """Each stage knows all labels used in the earlier voting stages."""
    data = _history()
    data["available_at"] = data.ds.shift(-2).fillna(data.ds)
    data.loc[:39, "available_at"] = data.ds[:40]
    fitted = forecast.Predictor(horizon=3, freq="D").fit(
        data,
        {
            "ridge": forecast.regression(
                lags=(3,), windows=(), ewm=(), calendar=False
            )
        },
        windows=(2, 2, 2),
        step=1,
        calibration_windows=1,
    )
    stages = fitted.ensemble_stages()
    validation = fitted.validation_predictions()
    assert validation.origin.nunique() == 2
    assert stages.windows.tolist() == [2, 2]
    assert pd.Timestamp(stages.released_through.iloc[0]) < pd.Timestamp(
        stages.first_origin.iloc[1]
    )
    assert (
        pd.Timestamp(stages.released_through.iloc[1]) < validation.origin.min()
    )
    assert (
        validation.available_at.max()
        < fitted.calibration_predictions().origin.min()
    )
    for stage in stages.itertuples():
        first = pd.Timestamp(stage.first_origin)
        last = pd.Timestamp(stage.last_origin)
        assert last - first == pd.Timedelta(1, "D")
        # Last target is at lead three, two days after this forecast origin.
        assert pd.Timestamp(stage.released_through) == last + pd.Timedelta(
            4, "D"
        )


def test_reuse_after_reload(tmp_path):
    """The predictor and metadata reader preserve selection evidence."""
    fitted = forecast.Predictor(horizon=2, freq="D").fit(
        _history(), windows=(1, 1, 1), calibration_windows=2
    )
    path = tmp_path / "model.zip"
    fitted.save(path)
    restored = forecast.Predictor.load(path)
    pd.testing.assert_frame_equal(fitted.predict(), restored.predict())
    pd.testing.assert_frame_equal(
        fitted.ensemble_stages(), restored.ensemble_stages()
    )
    with forecast.PredictorStore(path) as store:
        pd.testing.assert_frame_equal(
            fitted.ensemble_stages(), store.ensemble_stages()
        )


@pytest.mark.parametrize(
    "change",
    [
        {"base_votes": {"unknown": 1}},
        {"base_votes": {"bad": True}},
        {"prior_votes": [1]},
        {"counts": {}},
        {"first_origin": "not a date"},
        {"first_origin": 20240301},
        {"first_origin": "2024-03-15+00:00"},
        {"released_through": "2028-01-02"},
        {"windows": 0},
        {"extra": True},
    ],
)
def test_invalid_stage_evidence_rejected(tmp_path, change):
    """Tampered votes or inconsistent origin order must fail on load."""
    fitted = forecast.Predictor(horizon=2, freq="D").fit(
        _history(), windows=(1, 1)
    )
    path = tmp_path / "model.zip"
    fitted.save(path)
    with zipfile.ZipFile(path) as bundle:
        files = {name: bundle.read(name) for name in bundle.namelist()}
    metadata = json.loads(files["predictor.json"])
    metadata["stages"][0].update(change)
    files["predictor.json"] = json.dumps(metadata).encode()
    with zipfile.ZipFile(path, "w") as bundle:
        for name, contents in files.items():
            bundle.writestr(name, contents)
    with pytest.raises(ValueError):
        forecast.Predictor.load(path)


@pytest.mark.parametrize(
    "options",
    [
        {"windows": ()},
        {"windows": (1,)},
        {"windows": (1, 0)},
        {"windows": (True, 1)},
        {"windows": (1, 4.5)},
        {"windows": (50, 50)},
        {"windows": (1, 1), "cutoffs": ["2024-01-20"]},
        {"windows": (1, 1), "tuning_data": _history()},
        {"windows": (1, 1), "on_error": "skip"},
        {"windows": (1, 1), "time_limit": 1},
        {"windows": (1, 1), "patience": 1},
    ],
)
def test_invalid_schedule_preserves_earlier_fit(options):
    """Never silently change the selection policy or reuse evaluation data."""
    fitted = _fit(_history())
    with pytest.raises(ValueError):
        fitted.fit(_history(), **options)
    assert fitted.weights == {"low": 0.25, "high": 0.75}


def test_single_stage_has_no_extra_windows():
    """Integer windows retains the ordinary validation semantics."""
    fitted = forecast.Predictor(horizon=1, freq="D").fit(_history(), windows=2)
    assert fitted.ensemble_stages().empty
    assert fitted.validation_predictions().origin.nunique() == 2
