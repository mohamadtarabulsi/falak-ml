# SPDX-License-Identifier: SUL-1.0
"""Tests complete interval residual vectors and simultaneous scores."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _panel(issues=6):
    """Provides exact signed residuals at increasing scales across a panel."""
    rows = []
    for i, origin in enumerate(
        pd.date_range("2023-01-01", periods=issues, freq="2D", unit="ns")
    ):
        for j, slope in enumerate([1, -1, 0, 0.5]):
            horizon = 1 + j % 2
            date = origin + pd.Timedelta(horizon - 1, "D")
            center = 100 * i + j
            scale = i + j + 1
            for quantile, direction in [(0.1, -1), (0.9, 1)]:
                rows.append(
                    dict(
                        unique_id="AB"[j // 2],
                        model="example",
                        origin=origin,
                        horizon=horizon,
                        ds=date,
                        available_at=date,
                        actual=center + slope * (i + 1) * scale,
                        quantile=quantile,
                        prediction=center + direction * scale,
                        bridge=0,
                    )
                )
    return pd.DataFrame(rows)


def test_joint_draws():
    """A single historical issue provides all series and leads of each draw."""
    raw = _panel(5)
    expected = forecast.calibrate_joint_intervals(raw, num_samples=4)
    shuffled = raw.sample(frac=1, random_state=8)
    actual = forecast.calibrate_joint_intervals(shuffled, num_samples=4)
    pd.testing.assert_frame_equal(actual.paths, expected.paths)
    pd.testing.assert_frame_equal(actual.bands, expected.bands)
    bands = actual.bands
    assert bands.n_calibration.tolist() == np.repeat(np.arange(5), 4).tolist()
    assert not bands.calibrated[:-4].any()
    assert bands.calibrated[-4:].all()
    assert bands.factor[-4:].tolist() == [4.0] * 4
    assert (bands.loc[:15, "lower"] == bands.loc[:15, "raw_lower"]).all()
    assert (bands.loc[:15, "upper"] == bands.loc[:15, "raw_upper"]).all()
    center = np.arange(400, 404)
    scale = np.arange(5, 9)
    np.testing.assert_array_equal(bands.lower[-4:], center - scale * 4)
    np.testing.assert_array_equal(bands.upper[-4:], center + scale * 4)
    assert len(actual.paths) == 16
    assert actual.paths.source_origin.nunique() == 4
    for _, draw in actual.paths.groupby("sample"):
        assert draw.source_origin.nunique() == 1
        factor = (draw.source_origin.iat[0].day + 1) / 2
        expected_path = center + factor * scale * [1, -1, 0, 0.5]
        np.testing.assert_array_equal(draw.prediction, expected_path)


def test_scores():
    """Recomputes coverage, width and energy by hand on a single issue."""
    result = forecast.calibrate_joint_intervals(_panel(), num_samples=4)
    scores = result.scores(as_of="2023-01-12").iloc[0]
    assert (scores.n, scores.n_pending, scores.n_cold) == (1, 1, 4)
    assert (scores.raw_joint_coverage, scores.joint_coverage) == (0, 0)
    assert (scores.raw_marginal_coverage, scores.marginal_coverage) == (
        0.25,
        0.5,
    )
    assert (scores.raw_mean_width, scores.mean_width) == (13, 52)
    # Errors are collinear. Distances to truth have mean 2.5 times the
    # vector norm. The 6 sample pairs average 5 / 3 times that norm.
    norm = np.linalg.norm([5, -6, 0, 4])
    assert scores.energy == pytest.approx(norm * (2.5 - 5 / 6))
    assert scores.variogram > 0
    assert result.scores().n.iat[0] == 2
    with pytest.raises(ValueError, match="No released"):
        result.scores(as_of="2023-01-10")


def test_release_and_holdout():
    """A single pending outcome disqualifies its entire vector until release."""
    raw = _panel(7)
    past, future = raw.iloc[:40].copy(), raw.iloc[40:].copy()
    past.loc[:1, "available_at"] = future["origin"].min()
    result = forecast.calibrate_joint_intervals(past, future, num_samples=10)
    assert result.bands.n_calibration.tolist() == [4] * 4 + [5] * 4
    assert (result.bands.calibration_end < result.bands.origin).all()
    assert set(result.paths.source_origin) == set(past.origin)
    replacement = future.assign(actual=0.0)
    changed = forecast.calibrate_joint_intervals(
        past, replacement, num_samples=10
    )
    pd.testing.assert_frame_equal(
        result.paths.drop(columns="actual"),
        changed.paths.drop(columns="actual"),
    )
    assert changed.scores().joint_coverage.iat[0] == 0
    live = future.drop(columns=["actual", "available_at"])
    issued = forecast.calibrate_joint_intervals(past, live, num_samples=10)
    pd.testing.assert_frame_equal(
        issued.bands, result.bands.drop(columns=["actual", "available_at"])
    )
    with pytest.raises(ValueError, match="observed"):
        issued.scores()
    past.loc[:1, "actual"] = -1000
    perturbed = forecast.calibrate_joint_intervals(past, live, num_samples=10)
    assert perturbed.bands.factor.tolist() == [5.0] * 4 + [1000.0] * 4


def test_profile_and_spacing():
    """Matches full delay vectors and selects most recent releases first."""
    frame = _panel(13)
    raw = frame.iloc[:96].copy()
    raw.loc[[2, 3, 0, 1], "bridge"] = 1
    future = frame.iloc[96:]
    raw.loc[8:9, "available_at"] = future.origin.min() - pd.Timedelta(1, "ns")
    result = forecast.calibrate_joint_intervals(
        raw, future, window=4, stride=2, num_samples=10
    )
    assert result.bands.n_calibration.iat[0] == 4
    assert result.bands.calibration_end.iat[0] == raw.available_at.max()
    assert result.bands.factor.iat[0] == 11
    assert set(result.paths.source_origin.dt.day) == {3, 21, 17, 13}
    counts = result.paths.groupby("source_origin").size().sort_values()
    assert counts.tolist() == [8, 8, 12, 12]
    insufficient = forecast.calibrate_joint_intervals(raw, future, min_count=12)
    assert insufficient.paths.empty
    assert not insufficient.bands.calibrated.any()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": True},
        {"window": 3},
        {"window": 5, "min_count": 6},
        {"min_scale": np.inf},
        {"num_samples": 0},
        {"stride": 0},
        {"level": 0.6},
    ],
)
def test_arguments(kwargs):
    with pytest.raises(ValueError):
        forecast.calibrate_joint_intervals(_panel(), **kwargs)


def test_grids_and_release_guards():
    raw = _panel()
    past, future = raw.iloc[:40], raw.iloc[40:]
    for bad, message in [
        (future.assign(model="other"), "matching historical"),
        (future.drop(columns="bridge"), "matching series"),
        (future.replace({"A": "new"}), "matching series"),
        (future.assign(bridge=-1), "nonnegative bridge"),
        (past, "must precede"),
    ]:
        with pytest.raises(ValueError, match=message):
            forecast.calibrate_joint_intervals(past, bad)
    with pytest.raises(ValueError, match="complete"):
        forecast.calibrate_joint_intervals(raw.iloc[2:])
    other = raw.assign(model="other", bridge=1)
    with pytest.raises(ValueError, match="aligned"):
        forecast.calibrate_joint_intervals(pd.concat([raw, other]))
    combined = forecast.calibrate_joint_intervals(
        pd.concat([raw, other.assign(bridge=0)])
    )
    assert combined.scores().n.tolist() == [2, 2]


def test_degenerate():
    raw = _panel().assign(prediction=0)
    with pytest.raises(ValueError, match="zero-width"):
        forecast.calibrate_joint_intervals(raw)
    result = forecast.calibrate_joint_intervals(raw, min_scale=1)
    coordinates = ["unique_id", "horizon", "source_origin"]
    truth = raw.rename(columns={"origin": "source_origin"})
    check = result.paths.merge(
        truth[coordinates + ["actual"]].drop_duplicates(),
        on=coordinates,
        validate="many_to_one",
    )
    np.testing.assert_array_equal(check.prediction, check.actual_y)
    with pytest.raises(ValueError, match="numeric"):
        forecast.calibrate_joint_intervals(raw, min_scale=1e-320)


def test_statistical_adapter():
    """Uses the native seasonal naive interval without any median forecast."""
    models = pytest.importorskip("statsforecast.models")
    seasonal = forecast.statsforecast_quantiles(
        models.SeasonalNaive(season_length=7), quantiles=(0.1, 0.9)
    )
    raw = forecast.probabilistic(
        "examples/daily.csv", {"weekly": seasonal}, horizon=7, windows=7, step=7
    )
    result = forecast.calibrate_joint_intervals(raw, num_samples=5)
    scores = result.scores().iloc[0]
    assert scores.n == 3
    assert scores.n_components == 14
    assert np.isfinite(scores.energy)
