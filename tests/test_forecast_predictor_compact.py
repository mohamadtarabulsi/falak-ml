# SPDX-License-Identifier: SUL-1.0
"""Retaining a selection without unused estimators or their validation rows."""

import zipfile

import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.predictor_compact import compact_predictor

pytest.importorskip("sklearn")


def _data():
    return pd.DataFrame(
        {"ds": pd.date_range("2020-01-01", periods=63), "y": [2, 0, 1] * 21}
    )


@pytest.fixture(name="original", scope="module")
def _original():
    """The exact midpoint beats either candidate on both selection dates."""
    return forecast.Predictor(1).fit(
        _data().iloc[:60],
        models={
            "recent": forecast.model("naive"),
            "previous": forecast.model("seasonal", period=2),
            "spare": forecast.model("naive"),
        },
        windows=2,
        step=3,
        time_limit=80,
        calibration_windows=3,
    )


def _check_selection(compact, original):
    assert compact.model_names == ("recent", "previous", "ensemble")
    assert compact.weights == {"recent": 0.5, "previous": 0.5}
    assert compact.search_report == original.search_report
    assert compact.search_report is not None
    assert set(compact.fit_summary()["model"]) == set(compact.model_names)
    for method in ("validation_predictions", "calibration_predictions"):
        rows = getattr(original, method)()
        kept = rows.loc[rows.model != "spare"].reset_index(drop=True)
        pd.testing.assert_frame_equal(getattr(compact, method)(), kept)
    with pytest.raises(ValueError, match="Unknown model"):
        compact.predict(model="spare")
    pd.testing.assert_frame_equal(compact.predict(), original.predict())
    levels = (0.25, 0.5, 0.75)
    pd.testing.assert_frame_equal(
        compact.predict_quantiles(quantiles=levels),
        original.predict_quantiles(quantiles=levels),
    )
    pd.testing.assert_frame_equal(
        compact.predict_intervals(level=0.5),
        original.predict_intervals(level=0.5),
    )


def test_compact_preserves_selection_and_calibration(original, tmp_path):
    compact = compact_predictor(original)
    _check_selection(compact, original)
    actual = _data().iloc[60:61]
    assert set(compact.evaluate(actual)["model"]) == set(compact.model_names)
    before = tmp_path / "before"
    after = tmp_path / "after"
    original.save(before)
    compact.save(after)
    assert after.stat().st_size < before.stat().st_size
    with zipfile.ZipFile(after) as bundle:
        assert bundle.namelist() == ["predictor.json", "0.model", "1.model"]
    _check_selection(forecast.Predictor.load(after), original)


def test_keep_and_independent_updates(original):
    original_prediction = original.predict()
    for keep in ("spare", ["spare", "recent"]):
        kept = compact_predictor(original, keep=keep)
        assert kept.model_names == original.model_names
        pd.testing.assert_frame_equal(
            kept.predict(model="spare"), original.predict(model="spare")
        )
    compact = compact_predictor(compact_predictor(original))
    compact.update(_data().iloc[60:61]).refit_full()
    assert compact.origin > original.origin
    assert "spare" not in compact.model_names
    assert "spare" in original.model_names
    pd.testing.assert_frame_equal(original.predict(), original_prediction)


def test_compact_transferred_evidence(original, tmp_path):
    source = original.transfer(
        _data().iloc[:60].assign(unique_id="new"),
        use_source_calibration=True,
    )
    compact = compact_predictor(source)
    archive = tmp_path / "transferred"
    compact.save(archive)
    _check_selection(forecast.Predictor.load(archive), source)


def test_unselected_custom_candidate_need_not_support_archives(tmp_path):
    dummy = pytest.importorskip("sklearn.dummy")
    data = _data()
    models = {
        "custom": forecast.regression(
            dummy.DummyRegressor(strategy="constant", constant=10000),
            scale=False,
        ),
        "best": forecast.model("ridge"),
    }
    original = forecast.Predictor(1).fit(
        data.iloc[:60], models=models, windows=2, ensemble_size=1
    )
    assert original.weights == {"custom": 0.0, "best": 1.0}
    archive = tmp_path / "ridge"
    with pytest.raises(ValueError, match="Unsupported predictor estimator"):
        original.save(archive, data_only=True)
    compact_predictor(original).save(archive)
    restored = forecast.Predictor.load(archive)
    assert restored.model_names == ("best", "ensemble")
    pd.testing.assert_frame_equal(restored.predict(), original.predict())
    restored.update(data.iloc[60:61], refit=True)
    assert restored.origin == data.ds.iloc[61]


def test_unfitted():
    with pytest.raises(ValueError, match="Call fit"):
        compact_predictor(forecast.Predictor(1))


@pytest.mark.parametrize(
    "keep", [None, ["spare", "spare"], [None], "ensemble", "missing"]
)
def test_bad_candidate_names(original, keep):
    with pytest.raises(ValueError, match="keep"):
        compact_predictor(original, keep=keep)
