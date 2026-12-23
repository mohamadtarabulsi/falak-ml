# SPDX-License-Identifier: SUL-1.0
"""Exercise rolling ensemble selection from validation into live service."""

# Corrupt stored evidence to exercise provenance checks before reuse.
# pylint: disable=protected-access

import dataclasses
from pathlib import Path

import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.live_predictor import LivePredictor


def _series():
    return pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=60),
            "y": [0, 1] * 20 + [1] * 20,
        }
    )


def _base(windows=3, **kwargs):
    return forecast.Predictor(2, metric="mae").fit(
        _series()[:40],
        {"one": forecast.seasonal(1), "two": forecast.seasonal(2)},
        windows=windows,
        **kwargs,
    )


def test_seed_delays_switch_until_recent_evidence_outweighs_old():
    data = _series()
    base = _base()
    live = LivePredictor(base, seed_validation=True, ensemble_size=1)
    assert live.selection_predictions().empty
    initial = live.predict()
    live.update(data[40:41])
    assert live.selection_predictions().empty
    live.update(data[41:42])
    assert live.weights == {"one": 0.0, "two": 1.0}
    evidence = live.selection_predictions()
    assert set(evidence.origin) == set(data.ds.iloc[[36, 38, 40]])
    assert set(evidence.model) == {"one", "two"}
    evidence["prediction"] = -1
    assert live.selection_predictions().prediction.ge(0).all()
    # Only forecasts actually issued by the live service count for reporting.
    assert live.leaderboard().n.tolist() == [2] * 3
    assert live.forecasts.origin.eq(data.ds[40]).all()
    for start in (42, 44):
        live.predict()
        live.update(data[start : start + 2])
    assert set(live.selection_predictions().origin) == set(data.ds[40:46:2])
    assert live.weights == {"one": 1.0, "two": 0.0}
    assert live.updates.windows.tolist() == [0, 0] + [3] * 6
    assert not live.updates.refit.any()
    assert base.weights == {"one": 0.0, "two": 1.0}
    pd.testing.assert_frame_equal(initial, base.predict())


def test_overlapping_panel_release_resumes_rolling_selection(tmp_path):
    path = Path(__file__).resolve().parents[1] / "examples" / "daily.csv"
    data = pd.read_csv(path, parse_dates=["ds"])
    data["available_at"] = data.ds
    data.loc[:131, "available_at"] += pd.Timedelta(2, "D")
    data.loc[142:147, "available_at"] = data.ds[147]
    base = forecast.Predictor(3, metric="rmse").fit(
        data[:140],
        {"day": forecast.seasonal(1), "week": forecast.seasonal(7)},
        step=1,
        windows=4,
    )
    assert base._state.validation.bridge.max() > 0
    live = LivePredictor(
        base, seed_validation=True, ensemble_size=1, refit_every=3
    )
    live.predict()
    live.update(data[140:142])
    live.predict()
    live.update(data[142:148])
    evidence = live.selection_predictions()
    assert set(evidence.origin) == set(data.ds.iloc[[132, 134, 140, 142]])
    assert evidence.groupby(["model", "origin"]).size().eq(6).all()
    assert evidence.available_at.lt(live.origin).all()
    errors = (evidence.prediction - evidence.actual).pow(2)
    best = errors.groupby(evidence.model).mean().idxmin()
    assert live.weights[best] == 1.0
    assert live.leaderboard().n.tolist() == [12] * 3
    live.predict()
    archive = tmp_path / "rolling.falak"
    live.save(archive)
    restored = LivePredictor.load(archive)
    pd.testing.assert_frame_equal(restored.selection_predictions(), evidence)
    for current in (live, restored):
        current.update(data[148:154])
        assert current.updates.refit.iloc[-1]
        assert set(current.selection_predictions().origin) == set(
            data.ds.iloc[[134, 140, 142, 148]]
        )
    pd.testing.assert_frame_equal(restored.updates, live.updates)
    pd.testing.assert_frame_equal(restored.predict(), live.predict())


def test_require_live_outcomes_even_with_seed_and_limit_combined_history():
    data = _series()
    live = LivePredictor(
        _base(windows=5), seed_validation=True, min_windows=2, max_windows=3
    )
    live.update(data[40:42])
    live.predict()
    live.update(data[42:44])
    assert live.selection_predictions().empty
    live.predict()
    live.update(data[44:46])
    assert set(live.selection_predictions().origin) == set(
        data.ds[[38, 42, 44]]
    )
    assert live.updates.windows.tolist() == [0] * 4 + [3] * 2


@pytest.mark.parametrize(
    "field", ["actual", "available_at", "bridge", "n_train", "train_end", "ds"]
)
def test_bad_training_prefix_or_label_prevents_seeding(field):
    base = _base()
    validation = base._state.validation
    if field in ("actual", "bridge", "n_train"):
        validation.loc[0, field] += 1
    elif field == "available_at":
        validation.loc[0, field] = base.origin
    else:
        validation.loc[0, field] += pd.Timedelta(1, "D")
    with pytest.raises(ValueError, match="released history|available_at"):
        LivePredictor(base, seed_validation=True)


def test_bad_deployed_panel_or_vote_record_prevents_seeding(monkeypatch):
    base = _base()
    transferred = base.transfer(_series()[:40].assign(unique_id="new"))
    with pytest.raises(ValueError, match="deployed members"):
        LivePredictor(transferred, seed_validation=True)
    validation = base._state.validation
    validation.loc[validation.model == "ensemble", "prediction"] += 1
    with pytest.raises(ValueError, match="validation blend"):
        LivePredictor(base, seed_validation=True)
    seen = dataclasses.replace(base._state, validation=validation.drop(index=0))
    monkeypatch.setattr(type(base), "_state", seen)
    with pytest.raises(ValueError, match="complete validation"):
        LivePredictor(base, seed_validation=True)


def test_reject_missing_held_out_or_calibration_evidence():
    single = forecast.Predictor(2).fit_single(_series(), forecast.seasonal(1))
    for predictor in (single, _base(windows=(1, 1, 1))):
        with pytest.raises(ValueError, match="ordinary"):
            LivePredictor(predictor, seed_validation=True)
    with pytest.raises(ValueError, match="calibration"):
        LivePredictor(_base(calibration_windows=1), seed_validation=True)
    base = _base()
    with pytest.raises(ValueError, match="min_windows"):
        LivePredictor(base, min_windows=4, seed_validation=True)
    with pytest.raises(ValueError, match="boolean"):
        LivePredictor(base, seed_validation=1)
