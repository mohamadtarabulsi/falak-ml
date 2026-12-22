# SPDX-License-Identifier: SUL-1.0
"""Out-of-panel interval calibration with known finite-sample ranks."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("sklearn")


def _data(names="ab", start="2023-01-01", periods=80, factor=1.0):
    dates = pd.date_range(start, periods=periods)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates,
                    "y": factor
                    * (index + 1)
                    * np.arange(periods, dtype=float) ** 2,
                }
            )
            for index, name in enumerate(names)
        ],
        ignore_index=True,
    )


def _fit(data=None, calibration_windows=10, ridge=False):
    models = {"last": forecast.model("naive")}
    if ridge:
        models["ridge"] = forecast.regression()
    return forecast.Predictor(2, metric="mae").fit(
        _data() if data is None else data,
        models=models,
        windows=2,
        calibration_windows=calibration_windows,
    )


@pytest.fixture(name="model", scope="module")
def _model():
    return _fit()


@pytest.fixture(name="target")
def _target():
    return _data("xy", "2024-01-01")


def _source_errors(lead=1):
    origin = np.arange(60, 80, 2)
    errors = (origin + lead - 1) ** 2 - (origin - 1) ** 2
    return np.concatenate([errors, 2 * errors])


def test_replay_target_without_source_calibration(target):
    """Uses only target errors and tests a finite rank at the boundary."""
    predictor = _fit(calibration_windows=0)
    original = predictor.predict()
    run = predictor.transfer_intervals(
        target, windows=4, by=("unique_id", "horizon")
    )
    assert (run["n_calibration"] == 4).all()
    assert (run["effective_n"] == 4).all()
    assert (run["query_mass"] == 0.2).all()
    centers = np.repeat([79**2, 2 * 79**2], 2)
    np.testing.assert_array_equal(run["prediction"], centers)
    widths = [78**2 - 77**2, 79**2 - 77**2]
    np.testing.assert_array_equal(
        run["upper"] - centers, [*widths, *(np.array(widths) * 2)]
    )
    pd.testing.assert_frame_equal(predictor.predict(), original)


def test_weighted_query_mass_and_order(model, target):
    """Heavier target mass must widen the finite interval."""
    result = model.transfer_intervals(
        target,
        method="weighted_conformal",
        weights={"a": 1, "b": 1, "x": 1, "y": 5},
    )
    for lead in (1, 2):
        values = result.loc[result["horizon"] == lead]
        reference = np.sort(_source_errors(lead))
        np.testing.assert_allclose(values["query_mass"], [1 / 21, 5 / 25])
        np.testing.assert_allclose(
            values["upper"] - values["prediction"], reference[[16, 19]]
        )


def test_signed_and_distribution_scores(model, target):
    """Compares both signed order statistics to independent sorted ranks."""
    weights = dict.fromkeys("abxy", 2)
    for score in ("signed", "distribution"):
        output = model.transfer_intervals(
            target,
            method="weighted_conformal",
            weights=weights,
            score=score,
            lower_tail=0.25,
        )
        for lead in (1, 2):
            row = output.loc[output["horizon"] == lead].iloc[0]
            residuals = np.sort(_source_errors(lead))
            if score == "signed":
                low, high = residuals[0], residuals[17]
            else:
                low, high = -residuals[-1], residuals[15]
            assert row["lower"] == row["prediction"] + low
            assert row["upper"] == row["prediction"] + high


@pytest.mark.parametrize("scale", ["mad", "std"])
@pytest.mark.parametrize("weighted", [True, False])
def test_scale_alignment_uses_only_source_prefix(
    model, target, scale, weighted
):
    """Recovers the reference scale without using later calibration targets."""
    method = "scale_aligned_weighted" if weighted else "scale_aligned"
    result = model.transfer_intervals(
        target,
        method=method,
        scale=scale,
        weights=dict.fromkeys("abxy", 1) if weighted else None,
    )

    def size(length):
        delta = np.diff(np.arange(length) ** 2)
        if scale == "std":
            return delta.std(ddof=1)
        return np.median(np.abs(delta - np.median(delta)))

    for lead in (1, 2):
        values = result.loc[result["horizon"] == lead]
        q = _source_errors(lead)[8] / size(60) * size(80)
        np.testing.assert_allclose(
            values["upper"] - values["prediction"], [q, 2 * q]
        )


def test_target_error_ratio(model):
    target = _data("xy", "2024-01-01", factor=3)
    result = model.transfer_intervals(
        target, method="error_scaled", windows=10, model="last"
    )
    for lead in (1, 2):
        values = result.loc[result["horizon"] == lead]
        np.testing.assert_allclose(
            values["upper"] - values["prediction"],
            3 * np.sort(_source_errors(lead))[16],
        )


def test_estimated_density_ratios(model, target):
    result = model.transfer_intervals(
        target, method="weighted_conformal", cv=2, level=0.5
    )
    assert result["query_mass"].between(0, 0.5).all()
    assert result["effective_n"].between(10, 20).all()


def test_unequal_histories_and_overlap(tmp_path):
    predictor = _fit(ridge=True)
    path = tmp_path / "transfer.falak"
    predictor.save(path)
    new = _data("xy", "2024-01-01").iloc[3:]
    options = dict(step=1, windows=9, score="signed", model="ridge")
    observed = predictor.transfer_intervals(new, **options)
    assert (observed["n_calibration"] == 18).all()
    pd.testing.assert_frame_equal(
        observed,
        forecast.Predictor.load(path).transfer_intervals(new, **options),
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (dict(method="bad"), "method"),
        (dict(weights={}), "weighted"),
        (dict(method="scale_aligned", step=1), "replay"),
        (dict(method="scale_aligned", by=("unique_id",)), "matching"),
        (dict(method="scale_aligned", scale="bad"), "mad"),
        (dict(model="bad"), "model"),
        (dict(by=("horizon", "horizon")), "unique"),
        (dict(score="bad"), "score"),
        (dict(lower_tail=0.3), "absolute"),
        (dict(windows=2, level=0.95), "mass"),
        (dict(step=0), "step"),
    ],
)
def test_invalid_options(model, target, kwargs, match):
    with pytest.raises(ValueError, match=match):
        model.transfer_intervals(target, **kwargs)


@pytest.mark.parametrize(
    ("weights", "match"),
    [
        ([1, 2, 3, 4], "mapping"),
        ({"a": 1}, "weight"),
        (pd.Series(1, index=list("abxyy")), "weight"),
        (dict.fromkeys("abxy", "a"), "numeric"),
        (dict.fromkeys("abxy", np.inf), "finite"),
        (dict(a=0, b=0, x=1, y=1), "mass"),
        (dict(a=1, b=1, x=0, y=1), "positive"),
        (dict(a=1, b=1, x=1, y=5.01), "mass"),
    ],
)
def test_invalid_weights(model, target, weights, match):
    with pytest.raises(ValueError, match=match):
        model.transfer_intervals(
            target, method="weighted_conformal", weights=weights
        )


def test_input_guards(model, target):
    with pytest.raises(ValueError, match="new series"):
        model.transfer_intervals(_data())
    with pytest.raises(ValueError, match="Constant"):
        model.transfer_intervals(target.assign(y=1), method="scale_aligned")
    with pytest.raises(ValueError, match="calibration_windows"):
        _fit(calibration_windows=0).transfer_intervals(
            target, method="scale_aligned"
        )
    with pytest.raises(ValueError, match="zero error"):
        model.transfer_intervals(target.assign(y=1), method="error_scaled")
