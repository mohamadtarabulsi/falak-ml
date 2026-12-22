# SPDX-License-Identifier: SUL-1.0
"""Hand calculations for forecast metrics, grouping and joint risk."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.calibration_metrics import (
    distribution_diagnostics,
    quantile_risk,
)
from falak_ml.forecast.confusion import class_report, confusion_matrix
from falak_ml.forecast.evaluation import evaluate


def _point():
    dates = pd.date_range("2025-01-04", periods=2)
    return pd.DataFrame(
        {
            "unique_id": "a",
            "origin": dates[0],
            "ds": dates,
            "available_at": dates,
            "horizon": [1, 2],
            "reference": 0,
            "actual": [2, 6],
            "prediction": [3, 4],
            "model": "base",
        }
    )


def _samples():
    return pd.concat(
        [
            _point().assign(sample=0, prediction=[0, 8]),
            _point().assign(sample=1, prediction=[4, 4]),
        ]
    )


def test_extended_metrics_with_horizon_weights_and_scales():
    """The first three history values have a constant increment of two."""
    history = pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=5),
            "unique_id": "a",
            "available_at": pd.date_range("2025-01-01", periods=5),
            "y": [-4, -2, 0, 2, 6],
        }
    )
    result = evaluate(
        _point(), horizon_weight=[3, 1], history=history, extended=True
    ).iloc[0]
    for name, expected in {
        "mse": 1.75,
        "msse": 1.75 / 4,
        "maeb": 1.5,
        "wapeb": 0.5,
        "mape": 25 * (3 / 2 + 2 / 6),
        "ope": 25 / 3,
        "cv": 100 * np.sqrt(1.75) / 3,
        "marre": 31.25,
        "r2": 1 - 1.75 / 3,
        "autc": 0.375,
    }.items():
        assert result[name] == pytest.approx(expected), name
    assert "maeb" not in evaluate(_point())
    assert "msse" not in evaluate(_point(), extended=True)


def test_bias_cancellation_and_macro_average_change_model_scores():
    """Pooling hides the opposite bias on two different scales."""
    other = _point().assign(unique_id="b", actual=[8, 12], prediction=[7, 14])
    frame = pd.concat([other, _point()]).iloc[::-1]
    pooled = evaluate(frame, extended=True).iloc[0]
    macro = evaluate(frame, extended=True, series_average=True).iloc[0]
    assert pooled.maeb == 1.5
    assert pooled.wapeb == pytest.approx(1.5 / 7)
    assert macro.maeb == 2
    assert macro.wapeb == pytest.approx((2 / 4 + 2 / 10) / 2)
    assert macro.n == pooled.n == 4
    assert macro.n_misses == pooled.n_misses == 0
    pieces = evaluate(frame, extended=True, by=("unique_id",))
    assert pieces.wapeb.mean() == pytest.approx(macro.wapeb)


def test_undefined_ratios_propagate_and_zero_weight_omits_rows():
    zero = _point().assign(unique_id="zero", actual=0)
    macro = evaluate(
        pd.concat([_point(), zero]), series_average=True, extended=True
    )
    names = ["r2", "autc", "cv", "ope", "marre", "wapeb", "mape"]
    assert macro[names].isna().all().all()
    result = evaluate(
        _point().assign(actual=[0, 6]), horizon_weight=[0, 1], extended=True
    ).iloc[0]
    assert result.mape == pytest.approx(100 / 3)
    assert result.n == 1
    assert np.isnan(result.r2)
    with pytest.raises(ValueError, match="booleans"):
        evaluate(_point(), series_average=1)
    with pytest.raises(ValueError, match="booleans"):
        evaluate(_point(), extended="yes")
    # Long double is as short as double on Windows and Apple silicon.
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="mse|overflow"):
            evaluate(_point().assign(prediction=1e250), extended=True)


def test_central_intervals_match_sample_and_quantile_bounds():
    """Bounds are inclusive and distance is signed inside the interval."""
    samples = _samples().assign(actual=[1, 8, 1, 8])
    explicit = pd.concat(
        [
            _point().assign(quantile=q, prediction=prediction, actual=[1, 8])
            for q, prediction in (
                (0.1, [0.4, 4.4]),
                (0.25, [1, 5]),
                (0.75, [3, 7]),
                (0.9, [3.6, 7.6]),
            )
        ]
    )
    levels = (0.8, 0.5)
    result = distribution_diagnostics(samples, levels=levels)
    pd.testing.assert_frame_equal(
        result, distribution_diagnostics(explicit, levels=levels)
    )
    assert result["level"].tolist() == [0.5, 0.8]
    half, wide = result.iloc[0], result.iloc[1]
    assert half.n_intervals == half.n == 2
    assert half.coverage == 0.5
    assert half.coverage_gap == 0
    assert half.above_rate == 0.5
    assert half.below_rate == 0
    assert half.mean_width == 2
    assert half.interval_score == (2 + 6) / 2
    assert half.nonconformity == 0.5
    assert wide.nonconformity == pytest.approx((-0.6 + 0.4) / 2)
    grouped = distribution_diagnostics(samples, by=("unique_id", "horizon"))
    assert grouped["coverage"].tolist() == [1, 0]
    assert grouped["unique_id"].tolist() == ["a", "a"]


def test_joint_quantile_risk_depends_on_path_identity():
    """Marginal distributions agree but one process has constant total."""
    samples = _samples()
    coupled = samples.assign(model="coupled", prediction=[0, 4, 4, 8])
    frames = pd.concat([samples, coupled]).sample(frac=1, random_state=0)
    result = quantile_risk(frames, quantiles=[0.25, 0.75])
    assert result["actual_total"].eq(8).all()
    assert result["n_horizons"].eq(2).all()
    assert result["available_at"].eq(samples.available_at.max()).all()
    assert result.loc[result.model == "base", "quantile_risk"].eq(0).all()
    varying = result[result.model == "coupled"]
    np.testing.assert_allclose(varying.prediction_total, [6, 10])
    np.testing.assert_allclose(varying.quantile_risk, [0.125, 0.125])


def test_path_release_and_signed_denominators():
    frame = _samples()
    late = frame.available_at.max() + pd.Timedelta(10, "D")
    negative = frame.assign(actual=-1, available_at=[late, *frame.ds[1:2]] * 2)
    result = quantile_risk(negative)
    assert result.available_at.eq(late).all()
    np.testing.assert_allclose(result.quantile_risk, [9, 5, 1])
    assert quantile_risk(frame.assign(actual=0)).quantile_risk.isna().all()


def test_invalid_diagnostics():
    frame = _samples()
    with pytest.raises(ValueError, match="Group"):
        distribution_diagnostics(frame, by=("actual",))
    with pytest.raises(ValueError, match="levels"):
        distribution_diagnostics(frame, levels=None)
    with pytest.raises(ValueError, match="distinct"):
        distribution_diagnostics(frame, levels=(0.5, 0.5))
    with pytest.raises(ValueError, match="endpoints"):
        distribution_diagnostics(_point().assign(quantile=0.1))
    with pytest.raises(ValueError, match="levels"):
        quantile_risk(frame, quantiles=None)
    with pytest.raises(ValueError, match="sample paths"):
        quantile_risk(_point().assign(quantile=0.1))
    with pytest.raises(ValueError, match="consecutive leads"):
        quantile_risk(frame.assign(horizon=[1, 3, 1, 3]))
    with pytest.raises(ValueError, match="consecutive leads"):
        quantile_risk(frame.assign(ds=frame.origin))
    with pytest.raises(ValueError, match="range"):
        quantile_risk(frame.assign(actual=1e308))
    with pytest.raises(ValueError, match="range"):
        distribution_diagnostics(
            frame.assign(prediction=[-1e308] * 2 + [1e308] * 2)
        )


def _classes():
    return pd.DataFrame(
        {
            "model": "tree",
            "horizon": [1, 1, 2, 2],
            "actual": ["a", "a", "a", "b"],
            "prediction": ["a", "b", "b", "b"],
            "prob_a": [1, 0, 0, 0],
            "prob_b": [0, 1, 1, 1],
            "prob_c": 0,
        }
    )


def test_observed_predicted_and_unused_labels():
    report = class_report(_classes()).set_index("label")
    assert report.index.tolist() == ["a", "b", "c"]
    assert report["n"].eq(4).all()
    columns = ["support", "n_predicted", "tp", "fp", "fn", "tn"]
    assert report.loc["a", columns].tolist() == [3, 1, 1, 0, 2, 1]
    assert report.loc["b", columns].tolist() == [1, 3, 1, 2, 0, 1]
    assert report.loc["a", "precision"] == 1
    assert report.loc["a", "recall"] == pytest.approx(1 / 3)
    assert report.loc["a", "f1"] == 0.5
    assert report.loc["c", ["precision", "recall", "f1"]].isna().all()
    by_lead = class_report(_classes(), by=("horizon",))
    missing = by_lead[(by_lead.horizon == 1) & (by_lead.label == "b")].iloc[0]
    assert missing.f1 == missing.precision == 0
    assert np.isnan(missing.recall)


def test_long_confusion_matrix_counts_and_validates_probabilities():
    table = confusion_matrix(_classes(), by=("horizon",))
    assert len(table) == 18
    assert table.groupby("horizon").n.sum().tolist() == [2, 2]
    matrix = confusion_matrix(_classes()).pivot(
        index="actual", columns="prediction", values="n"
    )
    np.testing.assert_array_equal(matrix, [[1, 2, 0], [0, 1, 0], [0, 0, 0]])
    with pytest.raises(ValueError, match="sum"):
        confusion_matrix(_classes().assign(prob_c=0.3))
    with pytest.raises(ValueError, match="groups"):
        class_report(_classes(), by=("prediction",))
